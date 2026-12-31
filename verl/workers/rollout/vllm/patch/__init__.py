# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Temporary vLLM / vllm-ascend / ROCm upstream patches and reload workarounds.

Files in this subpackage work around upstream gaps or version-specific bugs and
should be removed once the corresponding upstream releases support them natively.

Modules:
- ``common_patch.py``: Common (platform-agnostic) upstream vLLM runtime and
  engine patches (e.g. IPv6 multi-DP coordination ``TCPStore`` workaround for
  ``ParallelConfig._pick_stateless_dp_port`` hardcoding ``socket.AF_INET``).
- ``npu_patch.py``: Ascend NPU (``vllm-ascend``) startup patches (ARM
  ``sched_yield``, DeepSeek-V4 weight-name normalization, rotary embedding,
  optional GLM-5.2 RMSNorm) and quantized weight-reload hooks
  (``ascend_weight_reload`` for MXFP8/MXFP4/ModelSlim RMSNorm bias).
- ``rocm_patch.py``: AMD ROCm / AITER weight-reload hooks
  (``rocm_weight_reload`` combining ``restore_moe_expert_maps`` after dummy
  init and ``refresh_rocm_attention_weight_caches`` for DeepSeek-V4 ``wo_a``).
- ``quant_patch.py``: GPU quantization patches, backend defaults, and refit
  helpers (NVIDIA-only DeepGEMM defaults, compressed-tensors MXFP4/MXFP8 and
  per-token NVFP4 MoE methods, NVFP4 runtime attestation, plus shared FP8
  ignore matching and KV-cache scale resets).
- ``model_patch.py``: Common (platform-agnostic) model-level patches and
  weight-loading helpers (MoE ``weight_loader`` patching, ``compute_logits``
  OOV/banned-token masking, and tied-embedding alias filtering).
- ``lora_patch.py``: Common LoRA adapter patches (``TensorLoRARequest``,
  ``VLLMHijack`` in-memory adapter loading, and ``resolve_weight_name`` for
  ``.base_layer`` / packed routed-expert namespaces).
"""
