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

import math
from typing import Any, Optional, Union

import torch
from torch import nn

from peft.tuners.lora import LoraLayer


class SharedLoraLayer(LoraLayer):
    """
    SharedLoRA layer: a shared readout matrix `lora_B` combined with per-objective projection matrices stored in
    `lora_A` as an `nn.ModuleDict` of `objective_i` entries.

    The update for objective `i` is `delta_i(x) = B @ A_i @ x`, i.e. exactly LoRA except that `A` is replicated per
    objective while `B` is shared.
    """

    def update_layer(
        self,
        adapter_name: str,
        r: int,
        lora_alpha: int,
        config,
        **kwargs,
    ) -> None:
        if r <= 0:
            raise ValueError(f"`r` should be a positive integer value but the value passed is {r}")

        if config.lora_bias:
            raise ValueError(
                f"lora_bias={config.lora_bias} is not supported for {self.__class__.__name__}, the shared readout "
                "matrix B has no bias."
            )

        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        if config.lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=config.lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout.update(nn.ModuleDict({adapter_name: lora_dropout_layer}))

        # Actual trainable parameters: a projection A_i per objective and one shared readout B. Keeping the weights
        # in the regular lora_A / lora_B module dicts (instead of a raw 3d parameter) ensures that peft's standard
        # save/load machinery works unchanged.
        self.lora_A[adapter_name] = nn.ModuleDict(
            {
                f"objective_{i}": nn.Linear(self.in_features, r, bias=False)
                for i in range(config.n_objectives)
            }
        )
        self.lora_B[adapter_name] = nn.Linear(r, self.out_features, bias=False)

        if config.use_rslora:
            self.scaling[adapter_name] = lora_alpha / math.sqrt(r)
        else:
            self.scaling[adapter_name] = lora_alpha / r
        self.use_rslora[adapter_name] = config.use_rslora

        self.active_objective = 0

        self.reset_shared_lora_parameters(adapter_name, config.init_lora_weights)

        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=config.inference_mode)

    def reset_shared_lora_parameters(self, adapter_name: str, init_lora_weights: Union[bool, Any]) -> None:
        """Initialize each objective's A with Kaiming uniform and the shared B with zeros, so that the adapter is a
        no-op at initialization for every objective."""
        if not init_lora_weights:
            return

        for objective_linear in self.lora_A[adapter_name].values():
            nn.init.kaiming_uniform_(objective_linear.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B[adapter_name].weight)

    def set_objective(self, objective: int) -> None:
        """Set the global default objective, which is used when no `objective_index` is passed to `forward`."""
        n_objectives = len(self.lora_A[self.active_adapters[0]])
        if not isinstance(objective, int) or isinstance(objective, bool) or not 0 <= objective < n_objectives:
            raise ValueError(f"objective should be an integer in [0, {n_objectives - 1}] but got {objective}")
        self.active_objective = objective

    def _low_rank_update(
        self,
        lora_A: nn.ModuleDict,
        lora_B: nn.Linear,
        x: torch.Tensor,
        objective_index: Optional[Union[int, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute the low rank part `B @ A_i @ x` of the output for the given objective(s)."""
        n_objectives = len(lora_A)

        if objective_index is None:
            objective_index = self.active_objective

        if isinstance(objective_index, int):
            if isinstance(objective_index, bool) or not 0 <= objective_index < n_objectives:
                raise ValueError(
                    f"objective_index should be an integer in [0, {n_objectives - 1}] but got {objective_index}"
                )
            # a single objective shared by all samples of the batch
            return lora_B(lora_A[f"objective_{objective_index}"](x))

        # per-sample objectives, one entry per sample of the batch
        objective = objective_index.to(device=x.device, dtype=torch.long)
        if objective.ndim != 1 or objective.shape[0] != x.shape[0]:
            raise ValueError(
                "objective_index passed as a tensor should be 1-dimensional with one entry per sample of the "
                f"batch, got shape {tuple(objective.shape)} for input of shape {tuple(x.shape)}"
            )
        if objective.numel() and (objective.min().item() < 0 or objective.max().item() >= n_objectives):
            raise ValueError(
                f"objective_index values should be in [0, {n_objectives - 1}] but got values in "
                f"[{objective.min().item()}, {objective.max().item()}]"
            )

        # gather the per-sample A weights and apply them with a batched matmul; the weights have shape (r, in_features)
        # as they belong to nn.Linear modules, so transpose to (in_features, r)
        a_weights = torch.stack([linear.weight for linear in lora_A.values()]).transpose(-2, -1)  # (n_obj, in, r)
        rows = x.reshape(-1, x.shape[-1])
        objective = objective.repeat_interleave(rows.shape[0] // objective.shape[0])
        a_selected = a_weights[objective]  # (batch_size * ..., in_features, r)
        low_rank = torch.bmm(rows.unsqueeze(1), a_selected).squeeze(1)  # (batch_size * ..., r)
        result = lora_B(low_rank)
        return result.reshape(*x.shape[:-1], -1)

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        raise NotImplementedError(
            "SharedLora layers cannot be merged into the base weights because the per-objective A matrices have no "
            "single merged delta. Use `unload()` to remove the adapter instead."
        )

    def unmerge(self) -> None:
        raise NotImplementedError(
            "SharedLora layers cannot be unmerged because the per-objective A matrices have no single merged delta. "
            "Use `unload()` to remove the adapter instead."
        )

    def get_delta_weight(self, adapter) -> torch.Tensor:
        raise NotImplementedError(
            "SharedLora layers have no single delta weight because the per-objective A matrices are personal. "
            "Use `unload()` to remove the adapter instead."
        )

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "shared_lora." + rep


class Linear(nn.Module, SharedLoraLayer):
    """SharedLoRA implemented in a dense layer, only `torch.nn.Linear` base layers are supported."""

    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        config,
        r: int = 0,
        lora_alpha: int = 1,
        **kwargs,
    ) -> None:
        super().__init__()
        SharedLoraLayer.__init__(self, base_layer, **kwargs)
        self._active_adapter = adapter_name
        self.update_layer(adapter_name, r, lora_alpha=lora_alpha, config=config, **kwargs)

    def forward(self, x: torch.Tensor, objective_index=None, *args: Any, **kwargs: Any) -> torch.Tensor:
        adapter_names = kwargs.get("adapter_names", None)
        if adapter_names is not None:
            raise TypeError(
                "Mixed-adapter batches via `adapter_names` are not supported by SharedLora, per-sample behavior "
                "is already available through `objective_index`."
            )

        result = self.base_layer(x, *args, **kwargs)
        if self.disable_adapters:
            return result

        torch_result_dtype = result.dtype
        for adapter_name in self.active_adapters:
            lora_A = self.lora_A[adapter_name]
            lora_B = self.lora_B[adapter_name]
            dropout = self.lora_dropout[adapter_name]
            scaling = self.scaling[adapter_name]

            x_ = self._cast_input_dtype(x, lora_A["objective_0"].weight.dtype)
            result = result + self._low_rank_update(lora_A, lora_B, dropout(x_), objective_index) * scaling

        result = result.to(torch_result_dtype)
        return result

    def __repr__(self) -> str:
        rep = super().__repr__()
        return "shared_lora." + rep
