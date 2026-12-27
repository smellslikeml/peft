# SharedLoRA

[**SharedLoRA**](https://huggingface.co/papers/2503.19201) (Personalized-Shared LoRA, PSLoRA) is a PEFT method for personalized adaptation, e.g. personalized RLHF reward modeling. It trains **one shared readout matrix `B`** while **every objective gets its own projection matrix `A`**. Per layer, the update for objective `i` is:

$$\delta_i(x) = B A_i x$$

This is exactly LoRA except that `A` is replicated per objective while `B` is shared. Compared to training one independent LoRA per objective, the shared `B` saves `(n_objectives - 1) × r × out_features` parameters per targeted layer.

At initialization, `A_i` uses Kaiming uniform init and the shared `B` is zero, so the adapter is a no-op for every objective. The objective can be selected globally via `set_objective`, or per sample by passing an `objective_index` tensor to the forward call. Because the per-objective `A` matrices have no single merged delta, SharedLoRA layers cannot be merged into the base weights; use `unload()` instead. Only `torch.nn.Linear` base layers are supported.

The abstract from the paper is:

*Personalization is a key requirement for reinforcement learning from human feedback (RLHF), as preferences vary substantially across individuals. However, training a separate reward model for every user is prohibitively expensive. We propose a shared low-rank adaptation approach that factorizes each user's reward adaptation into a personal projection matrix and a shared readout matrix. By sharing the readout across all users and personalizing only the low-rank projection, our approach substantially reduces the number of trainable parameters while retaining the ability to capture individual preferences. Experiments demonstrate that the proposed method achieves competitive reward accuracy to fully personalized LoRA at a fraction of the parameters.*

# API

## SharedLoraConfig

[[autodoc]] tuners.shared_lora.config.SharedLoraConfig

## SharedLoraModel

[[autodoc]] tuners.shared_lora.model.SharedLoraModel
