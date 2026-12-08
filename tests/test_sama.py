# Copyright 2026-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the SaMA tuner (arXiv:2611.04462), mirroring the paper's invariants.

The reparameterization claims under test (paper Eqs. 4/5/8, Def. A.1, Alg. 2, Thm. 3.1):
ΔW = s · P_l^T L P_r R with s = alpha · n1**0.25, effective rank n1·m2, and
n1·m2·n2 + m1·m2·n1 trainable parameters, with ΔW = 0 at init.
"""

import copy
import tempfile

import pytest
import torch
from torch import nn

from peft import PeftModel, SaMAConfig, get_peft_model
from peft.tuners.sama.layer import SaMALinear
from peft.utils import PeftType


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # in=16, out=32: n1=2 -> n2=8; m2=4 -> m1=8; q = n1*m2 = 8 <= min(32, 16)
        self.lin0 = nn.Linear(16, 32)
        self.relu = nn.ReLU()
        self.lin1 = nn.Linear(32, 8)

    def forward(self, x):
        return self.lin1(self.relu(self.lin0(x)))


def _make_layer(n1=2, m2=4, alpha=1.7, sigma=0.05, init_weights=True):
    torch.manual_seed(0)
    base = nn.Linear(16, 32, bias=False)
    config = SaMAConfig(n1=n1, m2=m2, alpha=alpha, sigma=sigma, init_weights=init_weights)
    return SaMALinear(base, "default", config=config), base, config


def _explicit_delta_weight(layer, adapter, alpha, n1, m2):
    """Independent construction of Eq. 4 via explicit perfect-shuffle matrices (Def. A.1)."""
    M, N = layer.out_features, layer.in_features
    m1, n2, q = M // m2, N // n1, n1 * m2
    L, R = layer.sama_L[adapter], layer.sama_R[adapter]

    def shuffle_mat(p, q_):
        eye = torch.eye(p * q_)
        idx = torch.arange(p * q_).reshape(p, q_).t().reshape(-1)
        return eye[idx]

    Rbd = torch.zeros(q, N)
    for j in range(n1):
        Rbd[j * m2 : (j + 1) * m2, j * n2 : (j + 1) * n2] = R[j]
    Lbd = torch.zeros(M, q)
    for i in range(m2):
        Lbd[i * m1 : (i + 1) * m1, i * n1 : (i + 1) * n1] = L[:, i, :]
    Pl, Pr = shuffle_mat(m1, m2), shuffle_mat(n1, m2)
    return (alpha * n1**0.25) * (Pl.T @ Lbd @ Pr @ Rbd)


class TestSaMA:
    def test_delta_weight_is_zero_at_init(self):
        # L = 0 at init -> ΔW = 0 exactly, so the adapted forward equals the base forward.
        layer, base, _ = _make_layer()
        assert torch.equal(layer.get_delta_weight("default"), torch.zeros(32, 16))
        x = torch.randn(5, 16)
        assert torch.equal(layer(x), base(x))

    def test_noop_when_init_weights_false(self):
        # Debug path: R is also zeroed, so ΔW stays 0 even after random L.
        layer, base, _ = _make_layer(init_weights=False)
        with torch.no_grad():
            layer.sama_L["default"].normal_(0, 0.3)
        x = torch.randn(5, 16)
        assert torch.equal(layer(x), base(x))

    def test_factored_forward_matches_materialized_delta(self):
        # Alg. 2 (factored forward) == materialized ΔW @ x (Eq. 4).
        layer, _, _ = _make_layer()
        with torch.no_grad():
            layer.sama_L["default"].normal_(0, 0.3)
            layer.sama_R["default"].normal_(0, 0.3)
        delta = layer.get_delta_weight("default")
        x = torch.randn(7, 16)
        expected = x @ delta.T
        assert torch.allclose(layer._factored_forward(x.float(), "default"), expected.float(), atol=1e-5)

    def test_delta_weight_matches_explicit_eq4(self):
        # The layer's materialization matches an independent explicit-shuffle construction of Eq. 4.
        n1, m2, alpha = 2, 4, 1.7
        layer, _, _ = _make_layer(n1=n1, m2=m2, alpha=alpha)
        with torch.no_grad():
            layer.sama_L["default"].normal_(0, 0.3)
            layer.sama_R["default"].normal_(0, 0.3)
        reference = _explicit_delta_weight(layer, "default", alpha, n1, m2)
        assert torch.allclose(layer.get_delta_weight("default"), reference, atol=1e-6)

    def test_rank_and_param_count(self):
        # Thm. 3.1: rank(ΔW) = n1·m2 (generic L, R); params = n1·m2·n2 + m1·m2·n1 exactly.
        n1, m2 = 2, 4
        layer, _, _ = _make_layer(n1=n1, m2=m2)
        with torch.no_grad():
            layer.sama_L["default"].normal_(0, 0.3)
            layer.sama_R["default"].normal_(0, 0.3)
        delta = layer.get_delta_weight("default")
        assert torch.linalg.matrix_rank(delta).item() == n1 * m2
        n1m2n2 = layer.sama_R["default"].numel()
        m1m2n1 = layer.sama_L["default"].numel()
        assert n1m2n2 == n1 * m2 * (16 // n1)
        assert m1m2n1 == (32 // m2) * m2 * n1
        assert n1m2n2 + m1m2n1 == n1 * m2 * (16 // n1) + (32 // m2) * m2 * n1

    def test_validated_budget_arithmetic(self):
        # Regression tie to the validated equal-budget cell: q_proj (3072->3072) + v_proj
        # (1024<-3072) with n1=m2=32 across Llama-3.2-3B's 28 layers is exactly 9,175,040
        # trainable parameters — the LoRA-r32 reference budget from the parity validation.
        torch.manual_seed(0)
        q = SaMALinear(
            nn.Linear(3072, 3072, bias=False),
            "default",
            config=SaMAConfig(n1=32, m2=32),
        )
        v = SaMALinear(
            nn.Linear(3072, 1024, bias=False),
            "default",
            config=SaMAConfig(n1=32, m2=32),
        )
        per_layer = q.sama_R["default"].numel() + q.sama_L["default"].numel()
        per_layer += v.sama_R["default"].numel() + v.sama_L["default"].numel()
        assert per_layer * 28 == 9_175_040

    def test_merge_unmerge_roundtrip(self):
        # merge() adds ΔW to the base weight, unmerge() restores it, and the merged forward
        # matches the factored (unmerged) forward.
        layer, base, _ = _make_layer()
        with torch.no_grad():
            layer.sama_L["default"].normal_(0, 0.3)
            layer.sama_R["default"].normal_(0, 0.3)
        w0 = base.weight.data.clone()
        delta = layer.get_delta_weight("default")
        x = torch.randn(5, 16)
        factored = layer(x)
        layer.merge()
        assert torch.allclose(base.weight.data, w0 + delta, atol=1e-6)
        assert torch.allclose(layer(x), factored, atol=1e-5)
        layer.unmerge()
        assert torch.allclose(base.weight.data, w0, atol=1e-5)
        assert torch.allclose(layer(x), factored, atol=1e-5)

    def test_disable_adapters_matches_base(self):
        torch.manual_seed(0)
        base = MLP()
        model = get_peft_model(copy.deepcopy(base), SaMAConfig(n1=2, m2=4, target_modules=["lin0"]))
        layer = model.base_model.model.lin0
        with torch.no_grad():
            layer.sama_L["default"].normal_(0, 0.3)
        x = torch.randn(5, 16)
        with torch.no_grad():
            adapted = model(x)
            assert not torch.allclose(adapted, base(x))  # sanity: the adapter is active
        with model.disable_adapter():
            assert torch.allclose(model(x), base(x))

    def test_gradients_reach_both_factors(self):
        # Both factors must be in the autograd graph (grad for R is zero-valued at init
        # because L = 0, mirroring LoRA's zero-B init, but the graph must reach it).
        layer, _, _ = _make_layer()
        layer(torch.randn(3, 16)).sum().backward()
        assert layer.sama_L["default"].grad is not None
        assert layer.sama_R["default"].grad is not None

    def test_config_validation(self):
        base = nn.Linear(16, 32, bias=False)
        with pytest.raises(ValueError, match="n1=5 must divide in_features=16"):
            SaMALinear(base, "default", config=SaMAConfig(n1=5, m2=4))  # 5 does not divide 16
        with pytest.raises(ValueError, match="m2=5 must divide out_features=32"):
            SaMALinear(base, "default", config=SaMAConfig(n1=2, m2=5))  # 5 does not divide 32
        with pytest.raises(ValueError, match="exceeds min"):
            SaMALinear(base, "default", config=SaMAConfig(n1=8, m2=8))  # q=64 > min(32, 16)

    def test_get_peft_model_dispatch_trainability_and_save_load(self):
        torch.manual_seed(0)
        base = MLP()
        n_trainable_before = sum(p.numel() for p in base.parameters() if p.requires_grad)
        peft_model = get_peft_model(copy.deepcopy(base), SaMAConfig(n1=2, m2=4, target_modules=["lin0"]))
        assert peft_model.peft_config["default"].peft_type == PeftType.SAMA
        layers = [m for m in peft_model.modules() if isinstance(m, SaMALinear)]
        assert len(layers) == 1
        # Only SaMA params are trainable; base weights are frozen.
        sama_params = layers[0].sama_R["default"].numel() + layers[0].sama_L["default"].numel()
        n_trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        assert n_trainable == sama_params
        assert n_trainable < n_trainable_before

        # ΔW = 0 at init: peft model output equals base model output before training.
        x = torch.randn(4, 16)
        with torch.no_grad():
            assert torch.allclose(peft_model(x), base(x))

        # Adapter round-trip: save, load into a deepcopy of the same base, reproduce the output.
        with torch.no_grad():
            layers[0].sama_L["default"].normal_(0, 0.3)
            layers[0].sama_R["default"].normal_(0, 0.3)
        with torch.no_grad():
            finetuned = peft_model(x)
        with tempfile.TemporaryDirectory() as tmp:
            peft_model.save_pretrained(tmp)
            loaded = PeftModel.from_pretrained(copy.deepcopy(base), tmp)
            with torch.no_grad():
                assert torch.allclose(loaded(x), finetuned, atol=1e-5)
            # ΔW round-trips as a materializable update: merged loaded model == finetuned output.
            merged = loaded.merge_and_unload()
            with torch.no_grad():
                assert torch.allclose(merged(x), finetuned, atol=1e-5)
