---
myst:
  heading_anchors: 6
---

# NPU Advanced Features Guide

> This document introduces the advanced features and optimization capabilities of the Ascend NPU in the verl ecosystem as a reference for developers.
>
> Last updated: 11/17/2026.

Configuration fragments with dots are Hydra overrides appended to the training command, not shell variable assignments. `+` adds new keys, and `++` adds or overwrites keys. `override_transformer_config` is passed through to the selected Megatron/MindSpeed backend, and not all of its fields need to appear in the verl dataclass or MindSpeed CLI parameters. The backend default values differ from the explicit settings in the example YAML: in the example, `use_fused_rotary_pos_emb=True` and `use_fused_swiglu=True` do not change the default value `False` of the `store_true` CLI; model-specific override values must be verified against the installed backend version.

---

## Contents

- [NPU Advanced Features Guide](#npu-advanced-features-guide)
  - [Table of Contents](#contents)
  - [1. Inference Backend Advanced Features](#1-advanced-features-of-the-inference-backend)
    - [1.1 vLLM Inference Backend](#11-vllm-inference-backend)
    - [1.2 SGLang Inference Backend](#12-sglang-inference-backend)
      - [Advanced Parameter Configuration](#advanced-parameter-configuration)
  - [2. Training Backend Advanced Features](#2-training-backend-advanced-features)
    - [2.1 FSDP Training Backend](#21-fsdp-training-backend)
    - [2.2 Megatron Training Backend](#22-megatron-training-backend)
      - [MindSpeed Monkey Patch Framework Principles](#mindspeed-monkey-patch-framework-principles)
      - [Megatron Advanced Parameter Configuration](#advanced-megatron-parameter-configuration)
        - [Memory and Computation Optimization](#memory-and-compute-optimization)
        - [Fused Operator Acceleration](#fused-operator-acceleration)
        - [Pipeline Parallelism Optimization](#pipeline-parallelism-optimization)
        - [Weight Management](#weight-management)
  - [3. Performance Optimization Features](#3-performance-optimization-features)
    - [3.1 Memory Optimization](#31-memory-optimization)
    - [3.2 Computation Acceleration](#32-compute-acceleration)
    - [3.3 Parallelism Strategies](#33-parallelism-strategy)
  - [4. Mixture of Experts (MoE) Features](#4-mixture-of-experts-moe-features)
    - [vLLM/SGLang Inference MoE Support](#vllmsglang-inference-moe-support)
    - [Megatron Training MoE Support](#megatron-training-moe-support)
  - [5. Limitations and Precautions](#5-limitations-and-precautions)
  - [Appendix: Parameter Quick Reference](#appendix-parameter-quick-reference)
    - [Inference Backend Parameter Quick Reference](#inference-backend-parameter-quick-reference)
    - [Training Backend Parameter Quick Reference](#training-backend-parameters-quick-reference)

---

## 1. Advanced Features of the Inference Backend

Currently, verl supports two mainstream inference backends, vLLM and SGLang, both of which run on the Ascend NPU. The following lists the advanced feature parameters supported by each backend.

### 1.1 vLLM Inference Backend

Ascend supports the vLLM inference backend through the **vllm-ascend plugin**. This plugin follows the [RFC](https://github.com/vllm-project/vllm/issues/11162) and provides a pluggable interface to decouple the Ascend NPU from vLLM.

---

### 1.2 SGLang inference backend

Ascend NPU supports related features through continuous development and maintenance in the SGLang community, which involves the following core components:

| Component | Description |
|:---|:---|
| [sgl_kernel_npu](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/sgl_kernel_npu/README.md) | A collection of optimized inference kernels for Ascend NPUs, including attention mechanisms, normalization, activation functions, LoRA adapters, and so on |
| [deepep](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md) | The Ascend implementation of DeepEP, providing highly optimized expert parallelism (EP) communication kernels for MoE models |

#### Advanced Parameter Configuration

| SGLang parameter | Corresponding verl general parameter | Description |
|:---|:---|:---|
| `attention_backend` | `actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend` | **Attention backend selection** — Set to `ascend` on the NPU to invoke the Ascend optimized kernel |
| `quantization` | `actor_rollout_ref.rollout.engine_kwargs.sglang.quantization` | **Quantization support** — Supports model quantization loading and inference |

> For more SGLang NPU feature parameters, refer to the [SGLang community NPU feature support documentation](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/ascend_npu_support_features).

---

## 2. Training backend advanced features

### 2.1 FSDP training backend

Ascend NPU provides FSDP-related support capabilities through `torch_npu`.

### 2.2 Megatron training backend

Megatron is a model parallelism training framework introduced by NVIDIA. To run it on an NPU, you must additionally install **MindSpeed** to provide underlying support. MindSpeed uses the **Monkey Patch** technique to transparently replace key Megatron components, achieving NPU adaptation.

#### MindSpeed Monkey Patch Framework Principles

**Trigger entry:**

```python
from mindspeed.megatron_adaptor import repatch
```

**Call chain:**

```text
repatch
├── Execute the megatron_adaptor.py module import
├── Import the features_manager module
├── Execute mindspeed/features_manager/__init__.py
├── @AutoExecuteFunction decorator triggers
├── patch_features() executes automatically
└── Perform apply_features_pre_patches and apply_features_patches operations
```

**Core components:**

| Component | Responsibility |
|:---|:---|
| `Patch` class | Implements dynamic replacement of functions or classes, and supports stacking multiple layers of decorators. |
| `parse_path()` | Dynamically imports and creates modules. |
| `MindSpeedPatchesManager` | A global singleton that manages all patch registrations. |
| `MindSpeedFeature` | The base Feature class. Each feature integrates into the patch system through inheritance. |

#### Advanced Megatron Parameter Configuration

##### Memory and Compute Optimization

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.override_transformer_config.deallocate_pipeline_outputs` | **Pipeline output deallocation** — Releases output data after the tensor is sent to the next PP stage, reducing peak device memory. The default value is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity` | **Recomputation granularity control** — Optional values are `full` or `selective`. If not set (`None`), no recomputation is performed. `full` recomputes the entire Transformer layer, and `selective` recomputes only the core attention part. The default value is `None`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method` | **Recomputation method** — Requires `recompute_granularity=full`. Optional values are `uniform` or `block`. The default value is `None`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers` | **Number of recomputation layers** — Requires `recompute_granularity=full`. When `recompute_method=uniform`, a larger value reduces device memory usage but increases computation cost. The number of model layers handled by the current process must be divisible by this value. The default value is `None`. |

##### Fused Operator Acceleration

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn` | **Flash Attention** — Whether to use Flash Attention to accelerate attention computation. The default value is `true`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb` | **Fused rotary position embedding** — Uses a fused operator to accelerate RoPE computation. The default value is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu` | **Fused SwiGLU** — Uses a fused operator to accelerate SwiGLU. The default value is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.persist_layer_norm` | **Persistent LayerNorm** — Uses a persistent strategy to optimize LayerNorm. The default value is `False`. |

##### Pipeline Parallelism Optimization

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.override_transformer_config.account_for_loss_in_pipeline_split` | **Loss layer pipeline split** — Treats the loss layer as a standard Transformer layer to participate in the pipeline split, default `False` |
| `actor_rollout_ref.actor.megatron.override_transformer_config.account_for_embedding_in_pipeline_split` | **Embedding layer pipeline split** — Treats the input embedding layer as a standard Transformer layer to participate in the pipeline split, default `False` |
| `actor_rollout_ref.actor.megatron.override_transformer_config.num_layers_in_first_pipeline_stage` | **First stage layer count** — Specifies the number of layers in the first pipeline stage, default `None` |
| `actor_rollout_ref.actor.megatron.override_transformer_config.num_layers_in_last_pipeline_stage` | **Last stage layer count** — Specifies the number of layers in the last pipeline stage, default `None` |

##### Weight Management

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.use_mbridge` | **Megatron-Bridge weight conversion** — Currently must remain `True` |
| `actor_rollout_ref.actor.megatron.use_dist_checkpointing` | **Distributed checkpoint** — Saves and loads weights in a distributed format, default `False` |
| `actor_rollout_ref.actor.megatron.dist_checkpointing_path` | **Distributed weight path** — Distributed checkpoint loading path, default `null` |

---

## 3. Performance Optimization Features

### 3.1 Memory Optimization

| Feature | Inference/Training | Description |
|:---|:---|:---|
| KV Cache dynamic release (`free_cache_engine`) | Inference (vLLM) | Automatically unloads the KV Cache after the generation phase. Enabled by default. |
| Memory saving mode (`enable_memory_saver`) | Inference (SGLang) | Supports dynamic device memory release and restoration. The default value in verl is `True`. |
| Parameter CPU offloading (`param_offload`) | Training (FSDP/Megatron) | Offloads model weights to the CPU. |
| Optimizer CPU offloading (`optimizer_offload`) | Training (FSDP/Megatron) | Offloads optimizer states to the CPU. |
| Chunked entropy calculation (`entropy_from_logits_with_chunking`) | Training (FSDP/Megatron) | Calculates entropy in chunks to reduce peak device memory. |
| Entropy calculation chunk size (`entropy_from_logits_chunk_size`) | Training (FSDP/Megatron) | The chunk size for entropy calculation. |
| Entropy calculation recomputation (`entropy_checkpointing`) | Training (FSDP) | Enables recomputation for entropy calculation. |
| Pipeline output deallocation (`deallocate_pipeline_outputs`) | Training (Megatron) | Deallocates passed tensors in pipeline parallelism scenarios. |
| Activation recomputation (`recompute_granularity`) | Training (Megatron) | Supports full and selective granularity. Leaving it empty (`None`) disables recomputation. |

### 3.2 Compute Acceleration

| Feature | Inference/Training | Description |
|:---|:---|:---|
| Chunked prefill (`enable_chunked_prefill`) | Inference (vLLM) | Splits large prefill into chunks and processes them with the decoding batch |
| Prefix caching (`enable_prefix_caching`) | Inference (vLLM) | Automatically caches shared prefixes to reduce redundant computation |
| Flash Attention | Training (Megatron) | Uses Flash Attention to accelerate attention computation; enabled by default |
| Fused rotary position embedding (`use_fused_rotary_pos_emb`) | Training (Megatron) | Uses fused operators to accelerate RoPE |
| Fused SwiGLU (`use_fused_swiglu`) | Training (Megatron) | Uses fused operators to accelerate the SwiGLU activation function |
| Persistent LayerNorm (`persist_layer_norm`) | Training (Megatron) | Optimizes the LayerNorm execution strategy |
| Group GEMM (`moe_grouped_gemm`) | Training (Megatron) | Group GEMM optimization for MoE scenarios |

### 3.3 Parallelism Strategy

| Parallelism type | vLLM | SGLang | FSDP | Megatron | Description |
|:---|:---|:---|:---|:---|:---|
| Data parallelism (DP) | ✅ | ✅ | ✅ | ✅ | Data dimension parallelism |
| Tensor parallelism (TP) | ✅ | ✅ | — | ✅ | Intra-layer tensor splitting |
| Pipeline parallelism (PP) | — | — | — | ✅ | Inter-layer pipeline splitting |
| Expert parallelism (EP) | ✅ | ✅ | — | ✅ | MoE expert dimension parallelism |
| Sequence parallelism (SP/Ulysses) | — | — | ✅ | ✅ | Sequence dimension splitting, supporting long sequences (no Ulysses configuration on the inference side; sequence splitting is completed internally by TP) |
| Context parallelism (CP) | ✅ | — | — | ✅ | Context parallel processing |

---

## 4. Mixture of Experts (MoE) Features

### vLLM/SGLang Inference MoE Support

- **Expert parallelism (EP)** — assigns different experts to different NPU devices by configuring the `ep_size` (SGLang) or `enable_expert_parallel` (vLLM) parameters.
- SGLang provides highly optimized EP communication kernels using [deepep](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md).

### Megatron Training MoE Support

| verl parameter | Description |
|:---|:---|
| `actor_rollout_ref.actor.megatron.expert_model_parallel_size` | Expert parallelism (EP) size. The default is `1`. |
| `actor_rollout_ref.actor.megatron.expert_tensor_parallel_size` | The TP extended EP size. The default is `null`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm` | **Group GEMM** — Uses Group GEMM to optimize expert computation in MoE scenarios. The default is `False`. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype` | **Routing data type** — The data type for routing and the weighted average of expert outputs. Optional values are `fp32` and `fp64`. The base default is `None` (explicitly set to `fp32` as needed) to improve stability in multi-expert scenarios. |

---

## 5. Limitations and Precautions

1. **Differences between FSDP1 and FSDP2**
   - `use_orig_params` only applies to FSDP1; `forward_prefetch` takes effect under both FSDP1 and FSDP2 (FSDP2 is implemented through `set_modules_to_forward_prefetch`, requiring PyTorch ≥ 2.5)
   - FSDP2 is the default recommended version. For API support, refer to [Ascend PyTorch Version Description](https://www.hiascend.com/document/detail/en/Pytorch/730/apiref/PyTorchNativeapi/docs/en/native_apis/pytorch_2-7-1/torch-distributed-fsdp.md)

2. **Recomputation parameter dependencies**
   - `recompute_method` takes effect only when `recompute_granularity='full'`
   - `recompute_num_layers` takes effect only when `recompute_granularity='full'`
   - When `recompute_method='uniform'`, `recompute_num_layers` indicates the number of Transformer layers in each recomputation unit. A larger value results in lower device memory usage but higher computation cost. Additionally, the number of model layers handled by the current process must be divisible by this value.

3. **SGLang NPU-specific configuration**
   - Set `attention_backend` to `ascend` to call the Ascend optimized kernel.
   - `enable_memory_saver` is enabled by default in verl and requires no additional configuration.

---

## Appendix: Parameter Quick Reference

### Inference Backend Parameter Quick Reference

| Parameter category | vLLM parameter | SGLang parameter | verl general parameter |
|:---|:---|:---|:---|
| Model path | `model` | `model_path` | `actor_rollout_ref.model.path` |
| Device memory control | `gpu_memory_utilization` | `mem_fraction_static` | `actor_rollout_ref.rollout.gpu_memory_utilization` |
| Graph mode | `enforce_eager` | `disable_cuda_graph` | `actor_rollout_ref.rollout.enforce_eager` |
| Quantization | `quantization` | `quantization` | `actor_rollout_ref.rollout.engine_kwargs.{vllm,sglang}.quantization` |
| Maximum sequence length | `max_model_len` | `context_length` | `actor_rollout_ref.rollout.max_model_len` |
| Maximum concurrency | `max_num_seqs` | `max_running_requests` | `actor_rollout_ref.rollout.max_num_seqs` |
| Tokenizer | `skip_tokenizer_init` | `skip_tokenizer_init` | `actor_rollout_ref.rollout.skip_tokenizer_init` |
| Remote code | `trust_remote_code` | `trust_remote_code` | `actor_rollout_ref.model.trust_remote_code` |
| TP parallelism | `tensor_parallel_size` | `tp_size` | `actor_rollout_ref.rollout.tensor_model_parallel_size` |
| DP parallelism | `data_parallel_size` | `dp_size` | `actor_rollout_ref.rollout.data_parallel_size` |
| EP parallelism | `enable_expert_parallel` | `ep_size` | `actor_rollout_ref.rollout.expert_parallel_size` |

### Training Backend Parameters Quick Reference

| Parameter category | FSDP parameter | Megatron parameter |
|:---|:---|:---|
| Parameter offload | `fsdp_config.param_offload` | `megatron.param_offload` |
| Optimizer offload | `fsdp_config.optimizer_offload` | `megatron.optimizer_offload` |
| Sequence parallelism | `ulysses_sequence_parallel_size` | `context_parallel_size` |
| Flash Attention | — | `override_transformer_config.use_flash_attn` |
| Recomputation granularity | — | `override_transformer_config.recompute_granularity` |
| Distributed checkpoint | — | `use_dist_checkpointing` |
