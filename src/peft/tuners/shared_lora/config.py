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

from dataclasses import dataclass, field

from peft.tuners.lora.config import LoraConfig
from peft.utils import PeftType


@dataclass
class SharedLoraConfig(LoraConfig):
    """
    This is the configuration class to store the configuration of a [`SharedLoraModel`].

    SharedLoRA trains one base LoRA adapter that is shared across multiple objectives (e.g. users or tasks), where
    each objective only adds a lightweight adjustment on top of the shared adapter: a small square linear head
    applied to the low-rank representation, and optionally a per-objective bias. This reduces the parameter count
    from O(objectives * r * (in + out)) for independent LoRA adapters to O(r * (in + out) + objectives * r^2) per
    layer. Which objective is used in the forward pass is controlled by [`~SharedLoraModel.set_objective`].

    Example:

    ```py
    >>> from peft import SharedLoraConfig, get_peft_model

    >>> config = SharedLoraConfig(r=8, n_objectives=3, target_modules=["q_proj", "v_proj"])
    >>> model = get_peft_model(base_model, config)
    >>> model.set_objective(0)  # or model.set_objective("objective_0")
    ```

    Args:
        n_objectives (`int`):
            The number of objectives (e.g. users or tasks) that share the base LoRA adapter. Each objective gets its
            own lightweight adjustment on top of the shared adapter.
        objective_bias (`bool`):
            Whether each objective additionally gets a trainable bias vector that is added to the layer output.
            Defaults to False.
    """

    n_objectives: int = field(
        default=1,
        metadata={
            "help": (
                "The number of objectives (e.g. users or tasks) that share the base LoRA adapter. Each objective "
                "gets its own lightweight adjustment on top of the shared adapter."
            )
        },
    )
    objective_bias: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether each objective additionally gets a trainable bias vector that is added to the layer "
                "output."
            )
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.SHARED_LORA
        if self.n_objectives < 1:
            raise ValueError(f"`n_objectives` should be a positive integer value but the value passed is "
                             f"{self.n_objectives}")
