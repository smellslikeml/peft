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

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from typing import Any

import torch

from peft.tuners.lora import LoraModel
from peft.utils.other import get_pattern_key

from .layer import Linear, SharedLoraLayer


def _objective_index_pre_forward_hook(target, args, kwargs, objective_index):
    kwargs["objective_index"] = objective_index
    return args, kwargs


class SharedLoraModel(LoraModel):
    """
    Creates SharedLoRA (Personalized-Shared LoRA, PSLoRA) model from a pretrained transformers model.

    SharedLoRA trains one shared readout matrix `B` while every objective gets their own projection matrix `A`,
    with the per-layer update `delta_i(x) = B @ A_i @ x`. It is based on the paper "A Shared Low-Rank Adaptation
    Approach to Personalized RLHF" (https://arxiv.org/abs/2503.19201).

    Args:
        model ([`torch.nn.Module`]): The model to be adapted.
        config ([`SharedLoraConfig`]): The configuration of the SharedLora model.
        adapter_name (`str`): The name of the adapter, defaults to `"default"`.

    Returns:
        `torch.nn.Module`: The SharedLora model.

    Example:

        ```py
        >>> from transformers import AutoModelForCausalLM
        >>> from peft import SharedLoraConfig, get_peft_model

        >>> base_model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
        >>> config = SharedLoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], n_objectives=3)
        >>> model = get_peft_model(base_model, config)
        ```

    **Attributes**:
        - **model** ([`~transformers.PreTrainedModel`]) -- The model to be adapted.
        - **peft_config** ([`SharedLoraConfig`]): The configuration of the SharedLora model.
    """

    # Note: don't redefine prefix or tuner_layer_cls here, it should be inherited from LoraModel
    def _create_and_replace(
        self,
        lora_config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key,
        **kwargs,
    ):
        if current_key is None:
            raise ValueError("Current Key shouldn't be `None`")

        # Regexp matching - Find key which matches current target_name in patterns provided
        r_key = get_pattern_key(lora_config.rank_pattern.keys(), current_key)
        alpha_key = get_pattern_key(lora_config.alpha_pattern.keys(), current_key)
        r = lora_config.rank_pattern.get(r_key, lora_config.r)
        alpha = lora_config.alpha_pattern.get(alpha_key, lora_config.lora_alpha)

        if isinstance(target, SharedLoraLayer):
            target.update_layer(
                adapter_name,
                r,
                lora_alpha=alpha,
                config=lora_config,
            )
            return

        if not isinstance(target, torch.nn.Linear):
            raise TypeError(
                f"Target module {target} is not supported. Currently, SharedLora only supports `torch.nn.Linear` "
                "base layers."
            )

        new_module = Linear(target, adapter_name, config=lora_config, r=r, lora_alpha=alpha)
        if adapter_name not in self.active_adapters:
            # adding an additional adapter: it is not automatically trainable
            new_module.requires_grad_(False)
        self._replace_module(parent, target_name, new_module, target)

    @classmethod
    def _remove_adapter_name_from_key(cls, key: str, adapter_name: str) -> str:
        key = super()._remove_adapter_name_from_key(key, adapter_name)
        # the per-objective projections are nested one level below the adapter name,
        # e.g. lin0.lora_A.default.objective_0.weight
        if f".{adapter_name}.objective_" in key:
            key = key.replace(f".{adapter_name}.objective_", ".objective_")
        return key

    @contextmanager
    def _enable_peft_forward_hooks(self, *args: Any, **kwargs: Any):
        # Mixed-adapter batches are not supported by SharedLora, raise instead of silently ignoring the argument.
        adapter_names = kwargs.pop("adapter_names", None)
        if adapter_names is not None:
            raise TypeError(
                "Mixed-adapter batches via `adapter_names` are not supported by SharedLora, per-sample behavior is "
                "already available through `objective_index`."
            )

        # If objective_index is passed as an argument, we inject it into the forward arguments of the SharedLora
        # layers, so that it does not reach the base model.
        objective_index = kwargs.pop("objective_index", None)
        if objective_index is None:
            yield
            return

        hook_handles = []
        for module in self.modules():
            if isinstance(module, SharedLoraLayer):
                pre_forward = partial(_objective_index_pre_forward_hook, objective_index=objective_index)
                handle = module.register_forward_pre_hook(pre_forward, with_kwargs=True)
                hook_handles.append(handle)

        yield

        for handle in hook_handles:
            handle.remove()

    def set_objective(self, objective: int) -> None:
        """Set the global default objective on all SharedLora layers, used when no `objective_index` is passed."""
        for module in self.model.modules():
            if isinstance(module, SharedLoraLayer):
                module.set_objective(objective)
