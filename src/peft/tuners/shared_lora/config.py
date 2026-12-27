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

from dataclasses import dataclass, field

from peft.tuners.lora import LoraConfig
from peft.utils import PeftType


@dataclass
class SharedLoraConfig(LoraConfig):
    """
    Configuration class for SharedLoRA (Personalized-Shared LoRA, PSLoRA).

    SharedLoRA trains one shared readout matrix `B` while every objective (e.g. a user in personalized RLHF) gets
    their own projection matrix `A`. Per layer, the update for objective `i` is `delta_i(x) = B @ A_i @ x`, i.e.
    LoRA except that `A` is replicated per objective while `B` is shared. Compared to training independent LoRAs
    per objective, the shared `B` saves `n_objectives - 1` times its parameter count.

    Args:
        n_objectives (`int`, *optional*, defaults to `1`):
            The number of personalization objectives. Each objective gets its own projection matrix `A`, while the
            readout matrix `B` is shared across all objectives. Must be a positive integer.

    All other arguments are the same as [`LoraConfig`].
    """

    n_objectives: int = field(
        default=1,
        metadata={
            "help": (
                "Number of personalization objectives. Each objective has its own projection matrix A, the readout "
                "matrix B is shared across objectives."
            )
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.SHARED_LORA
        if not isinstance(self.n_objectives, int) or isinstance(self.n_objectives, bool) or self.n_objectives < 1:
            raise ValueError(
                f"`n_objectives` should be a positive integer value but the value passed is {self.n_objectives}"
            )
