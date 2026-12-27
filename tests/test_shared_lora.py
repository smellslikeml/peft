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

import copy

import pytest
import torch
from torch import nn

from peft import (
    LoraConfig,
    PeftModel,
    PeftType,
    SharedLoraConfig,
    SharedLoraModel,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from peft.tuners.lora.layer import LoraLayer
from peft.tuners.shared_lora.layer import SharedLoraLayer


class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin0 = nn.Linear(32, 16)
        self.lin1 = nn.Linear(16, 8)

    def forward(self, x):
        return self.lin1(torch.tanh(self.lin0(x)))


def make_model(config, base=None):
    # when a base model is passed, it is deep-copied so that both models see identical base weights
    return get_peft_model(copy.deepcopy(base) if base is not None else MockModel(), config)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


class TestSharedLora:
    config = SharedLoraConfig(r=8, n_objectives=3, target_modules=["lin0", "lin1"], init_lora_weights=False)

    def test_config_peft_type(self):
        model = make_model(self.config)
        assert model.peft_config["default"].peft_type == PeftType.SHARED_LORA
        assert isinstance(model.base_model, SharedLoraModel)

    def test_layers_subclass_lora_layer(self):
        model = make_model(self.config)
        layers = [m for m in model.modules() if isinstance(m, SharedLoraLayer)]
        assert len(layers) == 2
        assert all(isinstance(layer, LoraLayer) for layer in layers)

    def test_untrained_adapter_is_noop(self):
        # With the default initialization, lora_B is zero, so the whole adapter output is zero and the model behaves
        # like the base model, for every objective.
        config = SharedLoraConfig(r=8, n_objectives=3, target_modules=["lin0", "lin1"])
        model = make_model(config)
        base = model.get_base_model()
        x = torch.randn(4, 32)
        for objective in range(3):
            model.set_objective(objective)
            assert torch.allclose(model(x), base(x))

    def test_objective_switching_changes_output(self):
        model = make_model(self.config)
        x = torch.randn(4, 32)

        outputs = []
        for objective in range(3):
            model.set_objective(objective)
            outputs.append(model(x))

        assert not torch.allclose(outputs[0], outputs[1])
        assert not torch.allclose(outputs[1], outputs[2])

        # switching by name gives the same result as switching by index
        model.set_objective(2)
        expected = model(x)
        model.set_objective("objective_2")
        assert torch.allclose(model(x), expected)
        assert model.base_model.model.lin0.active_objective == "objective_2"

    def test_set_objective_rejects_unknown(self):
        model = make_model(self.config)
        with pytest.raises(ValueError, match="Unknown objective"):
            model.set_objective("does_not_exist")
        with pytest.raises(ValueError, match="Unknown objective"):
            model.set_objective(99)

    def test_parameter_count_lower_than_independent_loras(self):
        shared_params = sum(p.numel() for p in make_model(self.config).parameters() if p.requires_grad)
        lora_config = LoraConfig(r=8, target_modules=["lin0", "lin1"], init_lora_weights=False)
        independent_params = 0
        for _ in range(3):
            model = make_model(lora_config)
            independent_params += sum(p.numel() for p in model.parameters() if p.requires_grad)

        assert shared_params < independent_params

    def test_objective_head_has_rank_squared_shape(self):
        model = make_model(self.config)
        heads = model.base_model.model.lin0.objective_heads["default"]
        assert sorted(heads.keys()) == ["objective_0", "objective_1", "objective_2"]
        assert all(head.weight.shape == (8, 8) for head in heads.values())

    def test_gradient_flows_to_shared_and_objective_params(self):
        model = make_model(self.config)
        x = torch.randn(4, 32)
        model.set_objective(1)
        model(x).pow(2).mean().backward()

        layer = model.base_model.model.lin0
        # the shared base adapter receives gradients ...
        assert layer.lora_A["default"].weight.grad.abs().sum() > 0
        assert layer.lora_B["default"].weight.grad.abs().sum() > 0
        # ... as does the head of the active objective
        assert layer.objective_heads["default"]["objective_1"].weight.grad.abs().sum() > 0

    def test_save_load_roundtrip_state_dict(self):
        base = MockModel()
        model = make_model(self.config, base)
        x = torch.randn(4, 32)
        model.set_objective("objective_2")
        expected = model(x)

        state_dict = get_peft_model_state_dict(model)
        assert any("objective_heads" in key for key in state_dict)
        # the adapter name must not be part of the saved keys
        assert not any(".default." in key for key in state_dict)

        model_loaded = make_model(self.config, base)
        set_peft_model_state_dict(model_loaded, state_dict)
        model_loaded.set_objective("objective_2")
        assert torch.allclose(model_loaded(x), expected, atol=1e-6)

    def test_objective_bias_save_load_roundtrip(self):
        config = SharedLoraConfig(r=8, n_objectives=2, target_modules=["lin0"], objective_bias=True)
        base = MockModel()
        model = make_model(config, base)
        x = torch.randn(4, 32)
        model.set_objective(1)
        expected = model(x)

        state_dict = get_peft_model_state_dict(model)
        assert any("objective_bias" in key for key in state_dict)

        model_loaded = make_model(config, base)
        set_peft_model_state_dict(model_loaded, state_dict)
        model_loaded.set_objective(1)
        assert torch.allclose(model_loaded(x), expected, atol=1e-6)

    def test_save_load_roundtrip_pretrained(self, tmp_path):
        base = MockModel()
        model = make_model(self.config, base)
        x = torch.randn(4, 32)
        model.set_objective(1)
        expected = model(x)

        model.save_pretrained(tmp_path)
        model_loaded = PeftModel.from_pretrained(copy.deepcopy(base), tmp_path)
        model_loaded.set_objective(1)
        assert torch.allclose(model_loaded(x), expected, atol=1e-6)

    def test_models_have_independent_objective_state(self):
        # switching the objective on one model must not affect another model
        model0 = make_model(self.config)
        model1 = make_model(self.config)
        model0.set_objective(1)
        assert model1.base_model.model.lin0.active_objective == "objective_0"

    def test_invalid_n_objectives(self):
        with pytest.raises(ValueError, match="`n_objectives` should be a positive integer"):
            SharedLoraConfig(r=8, n_objectives=0, target_modules=["lin0"])

    def test_unload_returns_base_model(self):
        model = make_model(self.config)
        x = torch.randn(4, 32)
        with model.disable_adapter():
            expected = model(x)
        unloaded = model.unload()
        assert torch.allclose(unloaded(x), expected)
