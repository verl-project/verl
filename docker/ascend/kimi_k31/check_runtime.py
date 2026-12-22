# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
"""Check the source-built model/operator interfaces with an exposed NPU."""

import ast
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path

import fla_npu  # noqa: F401
import torch_npu
import triton_ascend_kernels  # noqa: F401
from vllm.model_executor.models import ModelRegistry
from vllm.plugins import load_general_plugins

from verl.utils.distributed.device import get_npu_versions

if not torch_npu.npu.is_available():
    raise RuntimeError("Run this check with the Ascend devices and host driver mounted")
torch_npu.npu.set_device(0)
print("K31_HOST_DRIVER_CANN", get_npu_versions())
KimiK31ProForConditionalGeneration = importlib.import_module(
    "fsdp_turbo.models.kimi.kimi_k31_pro.dsa"
).KimiK31ProForConditionalGeneration
load_general_plugins()
supported = set(ModelRegistry.get_supported_archs())
rollout_architecture = "KimiK31ForConditionalGeneration"
if rollout_architecture not in supported:
    raise RuntimeError(f"The selected public vLLM/vLLM-Ascend refs do not register {rollout_architecture}")

# A K3 registry entry alone also passes on older MLA-only backends. Verify the
# public K3.1 DSA implementation and decoder dispatch in the installed source.
model_spec = importlib.util.find_spec("vllm_ascend.models.kimi_k3.kimi_k3")
if model_spec is None:
    raise RuntimeError("The selected public Ascend source has no Kimi K3.1 DSA implementation")
tree = ast.parse(Path(model_spec.origin).read_text())
classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
decoder = classes.get("AscendKimiDecoderLayer")
if (
    "AscendKimiDSAAttention" not in classes
    or decoder is None
    or not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "AscendKimiDSAAttention"
        for node in ast.walk(decoder)
    )
):
    raise RuntimeError("Kimi K3.1 requires DSA decoder dispatch; an MLA-only K3 backend is insufficient")

for operation in ("npu_lightning_indexer", "npu_sparse_flash_attention", "npu_sparse_flash_attention_grad"):
    if not callable(getattr(torch_npu, operation, None)):
        raise RuntimeError(f"The official image's TorchNPU is missing {operation}")

print("K31_NATIVE_MODEL", inspect.getfile(KimiK31ProForConditionalGeneration))
print("K31_ROLLOUT_ARCHITECTURE", rollout_architecture)
versions = {}
for package in ("torch", "torch-npu", "transformers", "vllm", "vllm-ascend", "fsdp-turbo"):
    versions[package] = importlib.metadata.version(package)
for module in ("vllm", "vllm_ascend", "fla_npu", "triton_ascend_kernels", "fsdp_turbo", "verl"):
    print("K31_IMPORT_ORIGIN", module, importlib.import_module(module).__file__)
print("K31_RUNTIME_VERSIONS", json.dumps(versions, sort_keys=True))
