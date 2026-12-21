# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
"""Check the source-built Python/operator interface without allocating an NPU."""

import importlib
import importlib.metadata
import inspect
import json

import fla_npu  # noqa: F401
import torch_npu
from fsdp_turbo.models.kimi.kimi_k31_pro.dsa import KimiK31ProForConditionalGeneration
from vllm.model_executor.models import ModelRegistry
from vllm.plugins import load_general_plugins

load_general_plugins()
supported = set(ModelRegistry.get_supported_archs())
kimi_architectures = supported.intersection(
    {"KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration", "KimiK31ProForConditionalGeneration"}
)
if not kimi_architectures:
    raise RuntimeError("The selected public vLLM/vLLM-Ascend refs do not register a Kimi K3.1 rollout architecture")

for operation in ("npu_lightning_indexer", "npu_sparse_flash_attention", "npu_sparse_flash_attention_grad"):
    if not callable(getattr(torch_npu, operation, None)):
        raise RuntimeError(f"The official image's TorchNPU is missing {operation}")

print("K31_NATIVE_MODEL", inspect.getfile(KimiK31ProForConditionalGeneration))
print("K31_ROLLOUT_ARCHITECTURES", sorted(kimi_architectures))
versions = {}
for package in ("torch", "torch-npu", "transformers", "vllm", "vllm-ascend", "fsdp-turbo"):
    versions[package] = importlib.metadata.version(package)
for module in ("vllm", "vllm_ascend", "fla_npu", "fsdp_turbo", "verl"):
    print("K31_IMPORT_ORIGIN", module, importlib.import_module(module).__file__)
print("K31_RUNTIME_VERSIONS", json.dumps(versions, sort_keys=True))
