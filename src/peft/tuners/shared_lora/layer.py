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

from typing import Any, Optional, Union

import torch
from torch import nn

from peft.tuners.lora.layer import LoraLayer

from .config import SharedLoraConfig


def objective_name(index: int) -> str:
    """Return the name of the objective with the given index, e.g. 0 -> "objective_0"."""
    return f"objective_{index}"


class SharedLoraLayer(LoraLayer):
    # All names of layers that may contain (trainable) adapter weights
    adapter_layer_names: tuple[str, ...] = LoraLayer.adapter_layer_names + ("objective_heads", "objective_bias")

    def __init__(self, base_layer: nn.Module, **kwargs) -> None:
        super().__init__(base_layer, **kwargs)
        self.objective_heads = nn.ModuleDict({})
        self.objective_bias = nn.ModuleDict({})
        # The name of the objective that is used in the forward pass, see `set_objective`
        self.active_objective = objective_name(0)

    def update_layer(
        self,
        adapter_name: str,
        r: int,
        lora_alpha: int,
        config: SharedLoraConfig,
        **kwargs,
    ) -> None:
        # The base LoRA weights (lora_A/lora_B) are shared across all objectives, super().update_layer creates them.
        super().update_layer(adapter_name, r, lora_alpha=lora_alpha, config=config, **kwargs)
        inference_mode = config.inference_mode

        # Lightweight per-objective adjustments: one square head on the low-rank representation per objective, and
        # optionally one bias vector per objective.
        self.objective_heads[adapter_name] = nn.ModuleDict(
            {objective_name(i): nn.Linear(r, r, bias=False) for i in range(config.n_objectives)}
        )
        if config.objective_bias:
            self.objective_bias[adapter_name] = nn.ParameterDict(
                {
                    objective_name(i): nn.Parameter(torch.zeros(self.out_features))
                    for i in range(config.n_objectives)
                }
            )

        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=inference_mode)

    def set_objective(self, objective: Union[str, int]) -> None:
        """Set the objective that is used in the forward pass of this layer.

        Args:
            objective (`str` or `int`):
                The name of the objective (e.g. "objective_0") or its index.
        """
        if isinstance(objective, int):
            objective = objective_name(objective)

        for adapter_name in self.objective_heads:
            if objective not in self.objective_heads[adapter_name]:
                raise ValueError(
                    f"Unknown objective '{objective}'. Available objectives: "
                    f"{sorted(self.objective_heads[adapter_name].keys())}"
                )

        self.active_objective = objective

    def get_delta_weight(self, adapter) -> torch.Tensor:
        """
        Compute the delta weight for the given adapter.

        Args:
            adapter (str):
                The name of the adapter for which the delta weight should be computed.
        """
        raise NotImplementedError("This method is not supported for SharedLoRA.")

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        raise NotImplementedError("This method is not supported for SharedLoRA.")

    def unmerge(self) -> None:
        raise NotImplementedError("This method is not supported for SharedLoRA.")

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "shared_lora." + rep


class Linear(nn.Module, SharedLoraLayer):
    # SharedLoRA implemented in a dense layer
    def __init__(
        self,
        base_layer,
        adapter_name: str,
        config: SharedLoraConfig,
        r: int = 0,
        lora_alpha: int = 1,
        is_target_conv_1d_layer: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        SharedLoraLayer.__init__(self, base_layer, **kwargs)

        self.fan_in_fan_out = config.fan_in_fan_out
        self._active_adapter = adapter_name
        self.update_layer(
            adapter_name,
            r,
            lora_alpha=lora_alpha,
            config=config,
            **kwargs,
        )
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if "adapter_names" in kwargs:
            raise TypeError(f"shared_lora.{self.__class__.__name__} does not support mixed adapter batches.")

        result = self.base_layer(x, *args, **kwargs)
        if self.disable_adapters:
            return result

        torch_result_dtype = result.dtype

        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A:
                continue

            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            x = self._cast_input_dtype(x, lora_A.weight.dtype)
            low_rank = lora_A(dropout(x))

            # The per-objective adjustment is applied to the low-rank representation of the shared base adapter.
            if active_adapter in self.objective_heads:
                heads = self.objective_heads[active_adapter]
                low_rank = heads[self.active_objective](low_rank)

            result = result + lora_B(low_rank) * scaling

            if active_adapter in self.objective_bias:
                biases = self.objective_bias[active_adapter]
                if self.active_objective in biases:
                    result = result + biases[self.active_objective]

        return result.to(torch_result_dtype)

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "shared_lora." + rep
