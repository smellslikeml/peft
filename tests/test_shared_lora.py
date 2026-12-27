# Copyright 2025-present the HuggingFace Inc. team.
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

import copy

import pytest
import torch
from torch import nn

from peft import (
    LoraConfig,
    PeftModel,
    SharedLoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from peft.tuners.shared_lora import SharedLoraLayer


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = nn.Linear(20, 32)
        self.relu = nn.ReLU()
        self.lin1 = nn.Linear(32, 16)

    def forward(self, X):
        return self.lin1(self.relu(self.lin0(X)))


def make_shared_lora_model(base_model=None, n_objectives=3, r=4, **kwargs):
    if base_model is None:
        base_model = SimpleNet()
    config = SharedLoraConfig(
        r=r,
        lora_alpha=2 * r,
        target_modules=["lin0", "lin1"],
        n_objectives=n_objectives,
        **kwargs,
    )
    return get_peft_model(copy.deepcopy(base_model), config)


def shared_lora_layers(model):
    return [module for module in model.modules() if isinstance(module, SharedLoraLayer)]


def perturb_shared_readout(model):
    """Perturb the shared readout B so that the adapter output is not trivially zero at init."""
    with torch.no_grad():
        for layer in shared_lora_layers(model):
            layer.lora_B["default"].weight.add_(torch.randn_like(layer.lora_B["default"].weight))


def test_noop_at_init_for_every_objective():
    torch.manual_seed(0)
    base_model = SimpleNet()
    model = make_shared_lora_model(base_model).eval()
    x = torch.randn(4, 20)

    with torch.no_grad():
        expected = base_model(x)
        for objective in range(3):
            model.set_objective(objective)
            assert torch.allclose(model(x), expected)


def test_output_differs_per_objective_after_training():
    torch.manual_seed(0)
    model = make_shared_lora_model().eval()
    # the shared readout B is zero at init, so perturb it first to make the adapter output nonzero
    perturb_shared_readout(model)
    x = torch.randn(4, 20)

    with torch.no_grad():
        outputs_before = [model(x, objective_index=objective) for objective in range(3)]

        # only objective 0's personal A matrix is modified; the shared readout B and the other objectives' A
        # matrices stay untouched, so only the output under objective 0 changes
        for layer in shared_lora_layers(model):
            layer.lora_A["default"]["objective_0"].weight.add_(
                torch.randn_like(layer.lora_A["default"]["objective_0"].weight)
            )

        assert not torch.allclose(model(x, objective_index=0), outputs_before[0])
        for objective in (1, 2):
            assert torch.allclose(model(x, objective_index=objective), outputs_before[objective])


def test_per_sample_objectives_match_individual_runs():
    torch.manual_seed(0)
    model = make_shared_lora_model().eval()
    perturb_shared_readout(model)
    x = torch.randn(3, 20)

    with torch.no_grad():
        mixed = model(x, objective_index=torch.tensor([0, 1, 2]))
        for i in range(3):
            single = model(x[i : i + 1], objective_index=i)
            assert torch.allclose(mixed[i : i + 1], single, rtol=1e-5, atol=1e-5)


def test_parameter_count():
    n_objectives, r = 3, 4
    model = make_shared_lora_model(n_objectives=n_objectives, r=r).eval()

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # lin0: n_objectives * 20 * r + r * 32, lin1: n_objectives * 32 * r + r * 16
    expected = n_objectives * 20 * r + r * 32 + n_objectives * 32 * r + r * 16
    assert n_trainable == expected

    # the shared readout B makes SharedLoRA smaller than independent LoRAs per objective
    lora_model = get_peft_model(
        SimpleNet(), LoraConfig(r=r, lora_alpha=2 * r, target_modules=["lin0", "lin1"])
    ).eval()
    n_trainable_lora = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    assert n_trainable == n_objectives * (20 * r + 32 * r) + (32 * r + 16 * r)
    assert n_trainable < n_objectives * n_trainable_lora


def test_gradient_isolation():
    torch.manual_seed(0)
    model = make_shared_lora_model()
    # the shared readout B is zero at init, which would make the gradients of all A matrices zero, so perturb it
    perturb_shared_readout(model)
    x = torch.randn(2, 20)

    model(x, objective_index=torch.tensor([0, 2])).sum().backward()

    for layer in shared_lora_layers(model):
        weights = layer.lora_A["default"]
        grad_0 = weights["objective_0"].weight.grad
        assert grad_0 is not None and torch.count_nonzero(grad_0) > 0
        # unused objectives are not part of the backward pass, but autograd may populate their grads with zeros
        grad_1 = weights["objective_1"].weight.grad
        assert grad_1 is None or torch.count_nonzero(grad_1) == 0
        grad_2 = weights["objective_2"].weight.grad
        assert grad_2 is not None and torch.count_nonzero(grad_2) > 0
        assert layer.lora_B["default"].weight.grad is not None


def test_state_dict_roundtrip():
    torch.manual_seed(0)
    base_model = SimpleNet()
    model = make_shared_lora_model(base_model).eval()
    perturb_shared_readout(model)
    x = torch.randn(4, 20)

    state_dict = get_peft_model_state_dict(model)
    assert state_dict
    for key in state_dict:
        assert "default" not in key
    objective_keys = [key for key in state_dict if "objective_0" in key]
    assert len(objective_keys) == 2  # one per targeted layer

    # use the same base model, as set_peft_model_state_dict only restores the adapter weights
    fresh_model = make_shared_lora_model(base_model).eval()
    result = set_peft_model_state_dict(fresh_model, copy.deepcopy(state_dict))
    assert not result.unexpected_keys  # the base weights are expected to be missing

    with torch.no_grad():
        for objective in range(3):
            assert torch.allclose(
                model(x, objective_index=objective), fresh_model(x, objective_index=objective)
            )


def test_save_load_pretrained_roundtrip(tmp_path):
    torch.manual_seed(0)
    base_model = SimpleNet()
    model = make_shared_lora_model(base_model).eval()
    perturb_shared_readout(model)
    x = torch.randn(4, 20)

    adapter_path = tmp_path / "shared_lora_adapter"
    model.save_pretrained(adapter_path)
    loaded_model = PeftModel.from_pretrained(copy.deepcopy(base_model).eval(), adapter_path).eval()

    with torch.no_grad():
        for objective in range(3):
            assert torch.allclose(
                model(x, objective_index=objective), loaded_model(x, objective_index=objective)
            )


def test_unload_returns_base_model():
    torch.manual_seed(0)
    base_model = SimpleNet().eval()
    model = make_shared_lora_model(base_model).eval()
    x = torch.randn(4, 20)

    unloaded = model.unload()
    assert isinstance(unloaded, SimpleNet)
    assert isinstance(unloaded.lin0, nn.Linear)
    with torch.no_grad():
        assert torch.allclose(unloaded(x), base_model(x))


def test_merge_raises():
    model = make_shared_lora_model()
    with pytest.raises(NotImplementedError, match="cannot be merged"):
        model.merge_and_unload()


@pytest.mark.parametrize("n_objectives", [0, -1, 1.5])
def test_invalid_n_objectives_raises(n_objectives):
    with pytest.raises(ValueError, match="n_objectives"):
        SharedLoraConfig(n_objectives=n_objectives)


def test_adapter_names_raises():
    torch.manual_seed(0)
    model = make_shared_lora_model()
    x = torch.randn(3, 20)
    with pytest.raises(TypeError, match="adapter_names"):
        model(x, adapter_names=["default"] * 3)


def test_forward_with_3d_input_and_per_sample_objectives():
    torch.manual_seed(0)
    model = make_shared_lora_model().eval()
    perturb_shared_readout(model)
    x = torch.randn(3, 5, 20)

    with torch.no_grad():
        mixed = model(x, objective_index=torch.tensor([0, 1, 2]))
        for i in range(3):
            single = model(x[i : i + 1], objective_index=i)
            assert torch.allclose(mixed[i : i + 1], single, rtol=1e-5, atol=1e-5)


def test_model_level_set_objective():
    torch.manual_seed(0)
    model = make_shared_lora_model().eval()
    model.set_objective(2)
    for layer in shared_lora_layers(model):
        assert layer.active_objective == 2

    x = torch.randn(4, 20)
    with torch.no_grad():
        assert torch.allclose(model(x), model(x, objective_index=2))

    with pytest.raises(ValueError, match="objective"):
        model.set_objective(3)
