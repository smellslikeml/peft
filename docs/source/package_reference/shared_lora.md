<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# SharedLoRA

SharedLoRA is a parameter-efficient fine-tuning technique for multi-objective adaptation (e.g. personalization for
multiple users or tasks). Instead of training one independent LoRA adapter per objective, SharedLoRA trains a **single
base LoRA adapter that is shared across all objectives** and gives each objective only a **lightweight adjustment**:
a small square linear head applied to the low-rank representation, and optionally a per-objective bias vector.

This reduces the per-layer parameter count from `O(objectives * r * (in_features + out_features))` for independent
LoRA adapters to `O(r * (in_features + out_features) + objectives * r^2)`, so the cost of adding another objective is
independent of the layer sizes. Which objective is used in the forward pass can be switched at inference time with
`set_objective`, e.g. to serve a different user per request.

Since the per-objective adjustment lives on the low-rank path, merging the adapter into the base weights is not
supported. SharedLoRA currently has the following additional constraints:
- Only `nn.Linear` layers are supported.
- Quantized layers are not supported.

## API

### SharedLoraConfig

[[autodoc]] tuners.shared_lora.config.SharedLoraConfig

### SharedLoraModel

[[autodoc]] tuners.shared_lora.model.SharedLoraModel
