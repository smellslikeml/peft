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

from __future__ import annotations

from typing import Union

import torch
from torch import nn

from peft.tuners.lora.model import LoraModel
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils.other import get_pattern_key

from .config import SharedLoraConfig
from .layer import Linear, SharedLoraLayer


class SharedLoraModel(LoraModel):
    """
    Creates a Shared Low-Rank Adaptation (SharedLoRA) model from a pretrained model.

    SharedLoRA trains one base LoRA adapter that is shared across multiple objectives (e.g. users or tasks), where
    each objective only adds a lightweight adjustment on top of the shared adapter: a small square linear head
    applied to the low-rank representation, and optionally a per-objective bias. Which objective is used in the
    forward pass can be switched at inference time with [`~SharedLoraModel.set_objective`].

    Args:
        model ([`torch.nn.Module`]): The model to be adapted.
        config ([`SharedLoraConfig`]): The configuration of the SharedLoRA model.
        adapter_name (`str`): The name of the adapter, defaults to `"default"`.

    Returns:
        `torch.nn.Module`: The SharedLoRA PEFT model.

    **Attributes**:
        - **model** ([`torch.nn.Module`]) -- The model to be adapted.
        - **peft_config** ([`SharedLoraConfig`]): The configuration of the SharedLoRA model.
    """

    prefix: str = "shared_lora_"
    tuner_layer_cls = SharedLoraLayer

    def _create_and_replace(
        self,
        shared_lora_config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key,
        **optional_kwargs,
    ):
        if current_key is None:
            raise ValueError("Current Key shouldn't be `None`")

        # Regexp matching - Find key which matches current target_name in patterns provided
        r_key = get_pattern_key(shared_lora_config.rank_pattern.keys(), current_key)
        alpha_key = get_pattern_key(shared_lora_config.alpha_pattern.keys(), current_key)
        r = shared_lora_config.rank_pattern.get(r_key, shared_lora_config.r)
        alpha = shared_lora_config.alpha_pattern.get(alpha_key, shared_lora_config.lora_alpha)

        if isinstance(target, SharedLoraLayer):
            target.update_layer(
                adapter_name,
                r,
                lora_alpha=alpha,
                config=shared_lora_config,
                target_name=current_key,
            )
            return

        if isinstance(target, BaseTunerLayer):
            target_base_layer = target.get_base_layer()
        else:
            target_base_layer = target

        if not isinstance(target_base_layer, torch.nn.Linear):
            raise ValueError(
                f"Target module {target} is not supported. Currently, only the following modules are supported: "
                "`torch.nn.Linear`."
            )

        new_module = Linear(
            target,
            adapter_name,
            r=r,
            lora_alpha=alpha,
            config=shared_lora_config,
            target_name=current_key,
        )
        if adapter_name not in self.active_adapters:
            # adding an additional adapter: it is not automatically trainable
            new_module.requires_grad_(False)
        self._replace_module(parent, target_name, new_module, target)

    @classmethod
    def _remove_adapter_name_from_key(cls, key: str, adapter_name: str) -> str:
        key = super()._remove_adapter_name_from_key(key, adapter_name)
        # The per-objective containers are nested as [adapter_name][objective], so the adapter name is not adjacent
        # to the last key segment and the generic removal above does not apply. Remove it explicitly, e.g.
        # "lin0.objective_heads.default.objective_0.weight" -> "lin0.objective_heads.objective_0.weight".
        parts = key.split(".")
        if "objective_heads" in parts or "objective_bias" in parts:
            key = ".".join(part for part in parts if part != adapter_name)
        return key

    def set_objective(self, objective: Union[str, int]) -> None:
        """Set the objective that is used in the forward pass of all SharedLoRA layers.

        Args:
            objective (`str` or `int`):
                The name of the objective (e.g. "objective_0") or its index.
        """
        for module in self.model.modules():
            if isinstance(module, SharedLoraLayer):
                module.set_objective(objective)
