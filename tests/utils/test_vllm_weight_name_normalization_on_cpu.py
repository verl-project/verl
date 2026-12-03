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

"""CPU tests for the receiver-side weight-name normalization in
``vLLMColocateWorkerExtension``.

Covers the regression that motivated reverting PR #5599: with LoRA enabled, vLLM
wraps *every* linear layer (exposing base weights under ``.base_layer``), while
Megatron only LoRA-wraps the user's target_modules and exports plain names for
the rest (e.g. the Qwen3.5-VL vision merger ``merger.linear_fc1``). The receiver
reconciles each name against the live vLLM namespace rather than a hard-coded
list. Imports *only* from ``verl.workers.rollout.vllm.utils`` (deps
stubbed) to prove the receiver is decoupled from ``megatron_peft_utils``.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _vocab_parallel_embedding_stubs():
    """Stubs standing in for vLLM's ``VocabParallelEmbedding``, or {} if vLLM is real.

    ``weight_update_utils`` imports that class at module scope for tied-alias
    detection, so loading it on CPU needs a placeholder. Nothing the CPU tests
    build is an embedding, so an empty class matches no module and yields no
    aliases -- the same answer the real class gives for those fakes.
    """
    try:
        importlib.import_module("vllm.model_executor.layers.vocab_parallel_embedding")
    except ImportError:
        pass
    else:
        return {}

    names = [
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.vocab_parallel_embedding",
    ]
    stubs = {name: sys.modules.get(name) or types.ModuleType(name) for name in names}
    stubs[names[-1]].VocabParallelEmbedding = type("VocabParallelEmbedding", (), {})
    return stubs


def _load_weight_update_utils():
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm/utils/weight_update_utils.py"
    spec = importlib.util.spec_from_file_location("weight_update_utils", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_reload_patch():
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm/patch/reload_patch.py"
    spec = importlib.util.spec_from_file_location("reload_patch", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None

    stubs = _vocab_parallel_embedding_stubs()
    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        spec.loader.exec_module(module)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return module


def _load_vllm_rollout_utils():
    """Load ``vllm/utils/vllm_utils.py`` with heavyweight deps stubbed (no GPU/vLLM needed)."""
    module_name = "verl.workers.rollout.vllm.utils.vllm_utils"
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm/utils/vllm_utils.py"

    fake_outputs = types.ModuleType("vllm.outputs")

    class _FakeRequestOutput:
        pass

    fake_outputs.RequestOutput = _FakeRequestOutput
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.outputs = fake_outputs

    # Stub ``vllm.lora.layers.base.BaseLayerWithLoRA`` WITHOUT ``load_weights`` --
    # the module-level probe (``"load_weights" in BaseLayerWithLoRA.__dict__``)
    # then falls to False, matching released vLLM. Tests that exercise the
    # newer-vLLM path monkeypatch ``_HAS_LORA_LOAD_WEIGHTS`` so both branches
    # are covered.
    fake_lora_base = types.ModuleType("vllm.lora.layers.base")

    class _FakeBaseLayerWithLoRA:
        pass

    fake_lora_base.BaseLayerWithLoRA = _FakeBaseLayerWithLoRA
    fake_lora_layers = types.ModuleType("vllm.lora.layers")
    fake_lora_layers.base = fake_lora_base
    fake_lora = types.ModuleType("vllm.lora")
    fake_lora.layers = fake_lora_layers
    fake_vllm.lora = fake_lora

    fake_vllm_rollout_pkg = types.ModuleType("verl.workers.rollout.vllm")
    fake_vllm_rollout_pkg.__path__ = [str(_REPO_ROOT / "verl/workers/rollout/vllm")]

    fake_vllm_rollout_patch_pkg = types.ModuleType("verl.workers.rollout.vllm.patch")
    fake_vllm_rollout_patch_pkg.__path__ = [str(_REPO_ROOT / "verl/workers/rollout/vllm/patch")]

    fake_vllm_rollout_utils_pkg = types.ModuleType("verl.workers.rollout.vllm.utils")
    fake_vllm_rollout_utils_pkg.__path__ = [str(_REPO_ROOT / "verl/workers/rollout/vllm/utils")]

    fake_vllm_lora = types.ModuleType("verl.workers.rollout.vllm.patch.lora_patch")

    class _FakeTensorLoRARequest:
        def __init__(self, *args, **kwargs):
            self.lora_name = kwargs.get("lora_name")
            self.lora_int_id = kwargs.get("lora_int_id")
            self.lora_path = kwargs.get("lora_path")
            self.peft_config = kwargs.get("peft_config")
            self.lora_tensors = kwargs.get("lora_tensors")

    class _FakeVLLMHijack:
        @staticmethod
        def hijack():
            return None

    fake_vllm_lora.TensorLoRARequest = _FakeTensorLoRARequest
    fake_vllm_lora.VLLMHijack = _FakeVLLMHijack

    fake_vllm_patch = types.ModuleType("verl.workers.rollout.vllm.patch.model_patch")
    fake_vllm_patch.patch_vllm_moe_model_weight_loader = lambda model: None
    fake_vllm_patch.monkey_patch_compute_logits = lambda *args, **kwargs: None

    fake_vllm_quant_patch = types.ModuleType("verl.workers.rollout.vllm.patch.quant_patch")
    fake_vllm_quant_patch.apply_vllm_quant_patches = lambda: None
    fake_vllm_quant_patch.configure_fp8_ignored_layers_match_mode = lambda config: None
    fake_vllm_quant_patch.is_quantized_model = lambda config: False
    fake_vllm_quant_patch.reset_uncalibrated_kv_cache_scales = lambda model: None

    fake_rocm_patch = types.ModuleType("verl.workers.rollout.vllm.patch.rocm_patch")
    fake_rocm_patch.restore_moe_expert_maps = lambda model: None
    fake_rocm_patch.refresh_rocm_attention_weight_caches = lambda model: None

    fake_bucketed_transfer = types.ModuleType("verl.workers.rollout.vllm.utils.bucketed_weight_transfer")
    fake_bucketed_transfer.BucketedWeightReceiver = None

    # NOTE: deliberately do NOT stub verl.plugin.platform. It is lightweight and
    # imports fine on CPU. verl.utils.distributed.device binds `get_platform` at import time, so
    # a `lambda: None` stub gets baked into verl.utils.distributed.device during this window;
    # because only the keys in `fakes` below are restored, that fake would leak
    # process-wide and later tests would crash in get_device_name() with
    # "'NoneType' object has no attribute 'device_name'".

    # Minimal stubs for the heavyweight vllm.lora.* imports pulled in by
    # ``verl/workers/rollout/vllm/patch/lora_patch.py`` (which defines ``resolve_weight_name``).
    # Only the symbols touched at import time need to exist.
    fake_lora_request = types.ModuleType("vllm.lora.request")
    fake_lora_request.LoRARequest = type("LoRARequest", (), {})
    fake_lora_utils = types.ModuleType("vllm.lora.utils")
    fake_lora_utils.get_adapter_absolute_path = lambda p: p
    fake_lora_worker_manager = types.ModuleType("vllm.lora.worker_manager")
    fake_lora_worker_manager.LRUCacheWorkerLoRAManager = type("LRUCacheWorkerLoRAManager", (), {})
    fake_lora_model = types.ModuleType("vllm.lora.lora_model")
    fake_lora_model.LoRAModel = type("LoRAModel", (), {})
    fake_lora_models = types.ModuleType("vllm.lora.models")
    fake_lora_models.LoRAModel = type("LoRAModel", (), {})

    fakes = {
        "vllm": fake_vllm,
        "vllm.outputs": fake_outputs,
        "vllm.lora": fake_lora,
        "vllm.lora.layers": fake_lora_layers,
        "vllm.lora.layers.base": fake_lora_base,
        "vllm.lora.request": fake_lora_request,
        "vllm.lora.utils": fake_lora_utils,
        "vllm.lora.worker_manager": fake_lora_worker_manager,
        "vllm.lora.lora_model": fake_lora_model,
        "vllm.lora.models": fake_lora_models,
        "verl.workers.rollout.vllm": fake_vllm_rollout_pkg,
        "verl.workers.rollout.vllm.patch": fake_vllm_rollout_patch_pkg,
        "verl.workers.rollout.vllm.patch.lora_patch": fake_vllm_lora,
        "verl.workers.rollout.vllm.patch.model_patch": fake_vllm_patch,
        "verl.workers.rollout.vllm.patch.quant_patch": fake_vllm_quant_patch,
        "verl.workers.rollout.vllm.patch.reload_patch": _reload_patch,
        "verl.workers.rollout.vllm.patch.rocm_patch": fake_rocm_patch,
        "verl.workers.rollout.vllm.utils": fake_vllm_rollout_utils_pkg,
        "verl.workers.rollout.vllm.utils.bucketed_weight_transfer": fake_bucketed_transfer,
        "verl.workers.rollout.vllm.utils.weight_update_utils": _weight_update_utils,
    }

    saved = {name: sys.modules.get(name) for name in fakes}
    try:
        sys.modules.update(fakes)
        # Load the real ``verl/workers/rollout/vllm/patch/lora_patch.py`` under the stubbed deps so
        # ``vllm_utils.py``'s ``from verl.workers.rollout.vllm.patch.lora_patch import resolve_weight_name``
        # resolves to the genuine function (with its module-level ``_HAS_LORA_LOAD_WEIGHTS``
        # probe falling to False since the stub ``BaseLayerWithLoRA`` has no load_weights).
        utils_path = _REPO_ROOT / "verl/workers/rollout/vllm/patch/lora_patch.py"
        utils_spec = importlib.util.spec_from_file_location(
            "verl.workers.rollout.vllm.patch.lora_patch_real", utils_path
        )
        utils_module = importlib.util.module_from_spec(utils_spec)
        assert utils_spec is not None and utils_spec.loader is not None
        utils_spec.loader.exec_module(utils_module)
        fake_vllm_lora.resolve_weight_name = utils_module.resolve_weight_name
        fake_vllm_lora._HAS_LORA_LOAD_WEIGHTS = utils_module._HAS_LORA_LOAD_WEIGHTS

        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        module._vllm_utils_real = utils_module
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return module


_weight_update_utils = _load_weight_update_utils()
_reload_patch = _load_reload_patch()
_vllm_rollout_utils = _load_vllm_rollout_utils()
vLLMColocateWorkerExtension = _vllm_rollout_utils.vLLMColocateWorkerExtension
# The real ``verl/workers/rollout/vllm/patch/lora_patch.py`` module hosting ``resolve_weight_name``
# (loaded under stubbed deps); monkeypatch its ``_HAS_LORA_LOAD_WEIGHTS`` to flip
# the vLLM-version branch under test.
_vllm_utils_real = _vllm_rollout_utils._vllm_utils_real
resolve_weight_name = _vllm_utils_real.resolve_weight_name


class _FakeMapper:
    """Minimal stand-in for vLLM ``WeightsMapper``.

    Mimics substring-based ``orig_to_new_substr`` / ``orig_to_new_stacked``
    mapping: each key is a substring that is replaced (once) in the name. This
    matches how the real mapper rewrites names like ``in_proj_qkv`` ->
    ``in_proj_qkvz`` regardless of the trailing ``.weight`` / ``.base_layer``.
    """

    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    def apply_list(self, names: list[str]) -> list[str]:
        out = []
        for name in names:
            mapped = name
            for substr, new in self.mapping.items():
                if substr in mapped:
                    mapped = mapped.replace(substr, new, 1)
            out.append(mapped)
        return out


class AutoWeightsLoader:
    """Stand-in for vLLM's flat loader that records what the resolver passes it."""

    def __init__(self, model):
        self.model = model

    def load_weights(self, weights):
        self.model.loaded = list(weights)
        return {name for name, _ in self.model.loaded}


class _FakeModel:
    """A fake vLLM model exposing only the introspection surface the resolver uses."""

    def __init__(self, params: dict[str, torch.Tensor], *, mapper=None, packed=None):
        # name -> tensor (for named_parameters / named_buffers)
        self._params = dict(params)
        self.hf_to_vllm_mapper = mapper
        self.packed_modules_mapping = packed

    def named_parameters(self, remove_duplicate: bool = False):
        del remove_duplicate
        yield from self._params.items()

    def named_modules(self, remove_duplicate: bool = False):
        # Flat fake: only the root, so tied-embedding alias detection finds nothing.
        del remove_duplicate
        yield "", self

    def named_buffers(self):
        return iter(())

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(weights)


class _FakeVllmConfig:
    def __init__(self, speculative_config=None, quant_config=None):
        self.speculative_config = speculative_config
        self.quant_config = quant_config
        self.model_config = types.SimpleNamespace()


def _make_worker(model):
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.model_runner = types.SimpleNamespace(model=model, vllm_config=_FakeVllmConfig(), drafter=None)
    worker._is_nvfp4_packed = False
    return worker


def _resolve(worker, model, name):
    del worker  # resolve_weight_name is a pure function (no worker state)
    names = {n for n, _ in model.named_parameters(remove_duplicate=False)}
    names.update(n for n, _ in model.named_buffers())
    return resolve_weight_name(model, name, names)


def _mapped(worker, model, name):
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    if mapper is None:
        return name
    out = mapper.apply_list([name])
    return out[0] if out else name


# ---------------------------------------------------------------------------
# The exact nohup.out failure: vision merger leaf param with .base_layer must
# resolve to the unwrapped name.
# ---------------------------------------------------------------------------


def test_vision_merger_base_layer_is_stripped():
    """Qwen3.5-VL ``merger.linear_fc1.base_layer.weight`` -> ``merger.linear_fc1.weight``."""
    model = _FakeModel(
        {
            "merger.linear_fc1.weight": torch.empty(0),
            "merger.linear_fc1.bias": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    assert _resolve(worker, model, "merger.linear_fc1.base_layer.weight") == "merger.linear_fc1.weight"
    assert _resolve(worker, model, "merger.linear_fc1.base_layer.bias") == "merger.linear_fc1.bias"


# ---------------------------------------------------------------------------
# Mixed LoRA model: language layers are LoRA-wrapped (have .base_layer), but
# the vision merger is a plain linear (no base_layer child). On vLLM 0.26.0
# the suffix must be stripped ONLY for the merger, not kept model-wide.
# ---------------------------------------------------------------------------


def test_mixed_model_vision_merger_strips_on_released_vllm():
    """vLLM 0.26.0 (_HAS_LORA_LOAD_WEIGHTS=False) with a mixed model: the
    vision merger's ``.base_layer.`` is stripped (no real base_layer child),
    while a coexisting LoRA-wrapped language leaf keeps the suffix."""
    # _HAS_LORA_LOAD_WEIGHTS defaults to False here (stub base layer), matching
    # vLLM 0.26.0.
    model = _FakeModel(
        {
            "merger.linear_fc1.weight": torch.empty(0),
            "merger.linear_fc1.bias": torch.empty(0),
            "language_model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    assert _resolve(worker, model, "merger.linear_fc1.base_layer.weight") == "merger.linear_fc1.weight"
    assert _resolve(worker, model, "merger.linear_fc1.base_layer.bias") == "merger.linear_fc1.bias"
    # The language leaf keeps .base_layer on vLLM 0.26.0.
    name = "language_model.model.layers.0.self_attn.q_proj.base_layer.weight"
    assert _resolve(worker, model, name) == name


def test_mixed_model_with_prefix_rewriting_mapper():
    """The Qwen3.5-VL regression: the Bridge exports language params under
    ``model.language_model.`` and the merger under ``model.visual.``, while the
    live vLLM namespace is ``language_model.model.`` / ``visual.``. vLLM's
    ``hf_to_vllm_mapper`` rewrites the prefixes (``orig_to_new_prefix``).

    The parent-has-base-layer check must consult the *mapper-rewritten* name --
    otherwise the LoRA-wrapped language leaf's real ``base_layer`` is invisible
    under the Bridge prefix and gets wrongly stripped, crashing
    ``AutoWeightsLoader`` (it then can't find ``layers.0.mlp.gate.weight``
    inside ``Qwen3_5Model``)."""
    mapper = _FakeMapper(
        {
            # substring replacements approximating WeightsMapper orig_to_new_prefix
            "model.visual.": "visual.",
            "model.language_model.": "language_model.model.",
        }
    )
    model = _FakeModel(
        {
            "language_model.model.layers.0.mlp.gate.base_layer.weight": torch.empty(0),
            "visual.merger.linear_fc1.weight": torch.empty(0),
            "visual.merger.linear_fc1.bias": torch.empty(0),
        },
        mapper=mapper,
    )
    worker = _make_worker(model)

    # Language leaf: incoming Bridge prefix differs from vLLM's; the real
    # base_layer child exists under the rewritten prefix -> KEEP the suffix.
    name = "model.language_model.layers.0.mlp.gate.base_layer.weight"
    assert _resolve(worker, model, name) == name
    # Merger: no base_layer child under either prefix -> STRIP.
    assert _resolve(worker, model, "model.visual.merger.linear_fc1.base_layer.weight") == (
        "model.visual.merger.linear_fc1.weight"
    )
    assert _resolve(worker, model, "model.visual.merger.linear_fc1.base_layer.bias") == (
        "model.visual.merger.linear_fc1.bias"
    )


# ---------------------------------------------------------------------------
# LoRA-wrapped language params KEEP .base_layer (the suffix is real there).
# ---------------------------------------------------------------------------


def test_lora_wrapped_base_layer_gets_stripped(monkeypatch):
    """A LoRA-wrapped leaf with .base_layer is stripped: vLLM's
    BaseLayerWithLoRA.load_weights delegates to AutoWeightsLoader(base_layer)
    which expects the inner name (no base_layer. prefix)."""
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)
    model = _FakeModel(
        {
            "language_model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    name = "language_model.model.layers.0.self_attn.q_proj.base_layer.weight"
    assert _resolve(worker, model, name) == ("language_model.model.layers.0.self_attn.q_proj.weight")


def test_missing_base_layer_not_added_on_newer_vllm(monkeypatch):
    """On newer vLLM, incoming without .base_layer is NOT suffixed --
    BaseLayerWithLoRA.load_weights delegates to AutoWeightsLoader(base_layer)
    expecting inner names."""
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)
    model = _FakeModel(
        {
            "language_model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    name = "language_model.model.layers.0.self_attn.q_proj.weight"
    assert _resolve(worker, model, name) == name


def test_missing_base_layer_is_added_on_released_vllm():
    """On released vLLM (no BaseLayerWithLoRA.load_weights), an incoming leaf
    without ``.base_layer`` is suffixed so the model's load_weights recurses
    into the ``base_layer`` child and matches the real param."""
    model = _FakeModel(
        {
            "language_model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    name = "language_model.model.layers.0.self_attn.q_proj.weight"
    assert _resolve(worker, model, name) == ("language_model.model.layers.0.self_attn.q_proj.base_layer.weight")


def test_suffixed_leaf_is_kept_on_released_vllm():
    """On released vLLM, an incoming ``.base_layer.`` leaf is kept as-is
    (the loader recurses and matches the suffixed param -- the strip is gated
    off when the model has ``.base_layer`` params and the version is old)."""
    model = _FakeModel(
        {
            "language_model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    name = "language_model.model.layers.0.self_attn.q_proj.base_layer.weight"
    assert _resolve(worker, model, name) == name


# ---------------------------------------------------------------------------
# Non-leaf fused-MoE expert alias: strip Bridge-inserted .base_layer.
# ---------------------------------------------------------------------------


def test_expert_alias_base_layer_gets_stripped():
    """``experts.base_layer.gate_up_proj`` (non-leaf) -> ``experts.gate_up_proj`` when that exists."""
    model = _FakeModel(
        {
            "language_model.model.layers.0.mlp.experts.gate_up_proj": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    name = "language_model.model.layers.0.mlp.experts.base_layer.gate_up_proj"
    assert _resolve(worker, model, name) == "language_model.model.layers.0.mlp.experts.gate_up_proj"


def test_packed_routed_expert_alias_not_routed_with_lora():
    """Qwen3.5 routed experts: the packed ``experts.gate_up_proj`` alias matches
    ``MoERunner.load_weights`` directly, so it must not gain a ``.base_layer.``."""
    model = _FakeModel(
        {
            "language_model.model.layers.0.mlp.experts.base_layer.routed_experts.w13_weight": torch.empty(0),
            "language_model.model.layers.0.mlp.experts.base_layer.routed_experts.w2_weight": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    incoming = "language_model.model.layers.0.mlp.experts.gate_up_proj"
    assert _resolve(worker, model, incoming) == incoming
    assert _resolve(worker, model, "language_model.model.layers.0.mlp.experts.down_proj") == (
        "language_model.model.layers.0.mlp.experts.down_proj"
    )


def test_packed_routed_expert_alias_not_routed_without_lora():
    """Without a LoRA experts.base_layer, packed aliases stay unchanged
    (AutoWeightsLoader dispatches directly to the MoERunner)."""
    model = _FakeModel({"language_model.model.layers.0.mlp.experts.gate_up_proj": torch.empty(0)})
    worker = _make_worker(model)

    incoming = "language_model.model.layers.0.mlp.experts.gate_up_proj"
    assert _resolve(worker, model, incoming) == incoming


# ---------------------------------------------------------------------------
# Packed/stacked names: the resolver toggles ``.base_layer`` on the UNMAPPED
# name (deciding the toggle via the mapper AND ``packed_modules_mapping``), but
# returns the unmapped form so vLLM's own ``load_weights`` does the stacking
# (returning the mapped name would double-map, e.g. ``in_proj_qkvz`` ->
# ``in_proj_qkvzz`` with a wrong shard_id).
# ---------------------------------------------------------------------------


def test_unpacked_proj_exists_via_packed_owner():
    """An unpacked alias whose packed owner exists is returned unchanged."""
    model = _FakeModel(
        {"language_model.model.layers.0.self_attn.qkv_proj.weight": torch.empty(0)},
        packed={"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
    )
    worker = _make_worker(model)

    incoming = "language_model.model.layers.0.self_attn.q_proj.weight"
    assert _resolve(worker, model, incoming) == incoming


def test_stacked_gdn_in_proj_not_double_mapped(monkeypatch):
    """GDN ``in_proj_qkv`` is NOT suffixed with ``.base_layer`` on newer vLLM --
    the name stays unmapped so vLLM's mapper stacks it cleanly."""
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)
    mapper = _FakeMapper({".in_proj_qkv.": ".in_proj_qkvz."})
    model = _FakeModel(
        {"language_model.model.layers.0.linear_attn.in_proj_qkvz.base_layer.weight": torch.empty(0)},
        mapper=mapper,
    )
    worker = _make_worker(model)

    incoming = "language_model.model.layers.0.linear_attn.in_proj_qkv.weight"
    resolved = _resolve(worker, model, incoming)
    # No .base_layer added on newer vLLM.
    assert resolved == incoming
    # vLLM's mapper then maps it cleanly (single z):
    assert _mapped(_make_worker(model), model, resolved) == (
        "language_model.model.layers.0.linear_attn.in_proj_qkvz.weight"
    )


def test_shared_expert_packed_owner_no_base_layer_on_newer_vllm(monkeypatch):
    """On newer vLLM, shared expert gate_proj.weight is NOT suffixed with
    .base_layer -- vLLM's mapper stacks gate_proj -> gate_up_proj and
    BaseLayerWithLoRA.load_weights handles the inner name."""
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)
    mapper = _FakeMapper({".shared_expert.gate_proj.": ".shared_expert.gate_up_proj."})
    model = _FakeModel(
        {"language_model.model.layers.0.mlp.shared_expert.gate_up_proj.base_layer.weight": torch.empty(0)},
        mapper=mapper,
        packed={"gate_up_proj": ["gate_proj", "up_proj"]},
    )
    worker = _make_worker(model)

    incoming = "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight"
    resolved = _resolve(worker, model, incoming)
    assert resolved == incoming
    assert _mapped(_make_worker(model), model, resolved) == (
        "language_model.model.layers.0.mlp.shared_expert.gate_up_proj.weight"
    )


def test_mapper_alias_left_to_vllm_mapper():
    """A logical alias absent on the model is returned unchanged (not pre-mapped)."""
    model = _FakeModel(
        {"language_model.model.layers.0.mlp.experts.base_layer.w13_weight": torch.empty(0)},
        mapper=_FakeMapper(
            {
                "language_model.model.layers.0.mlp.experts.gate_up_proj": (
                    "language_model.model.layers.0.mlp.experts.base_layer.w13_weight"
                )
            }
        ),
    )
    worker = _make_worker(model)

    incoming = "language_model.model.layers.0.mlp.experts.gate_up_proj"
    assert _resolve(worker, model, incoming) == incoming


# ---------------------------------------------------------------------------
# Already-correct names are a no-op (the common case for non-VLM LoRA).
# ---------------------------------------------------------------------------


def test_already_matching_name_is_noop():
    model = _FakeModel({"language_model.model.layers.0.self_attn.q_proj.weight": torch.empty(0)})
    worker = _make_worker(model)

    assert _resolve(worker, model, "language_model.model.layers.0.self_attn.q_proj.weight") == (
        "language_model.model.layers.0.self_attn.q_proj.weight"
    )


def test_truly_unknown_name_strips_base_layer(monkeypatch):
    """Even unknown names have ``.base_layer.`` stripped on newer vLLM."""
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)
    model = _FakeModel({"a.base_layer.weight": torch.empty(0)})
    worker = _make_worker(model)

    assert _resolve(worker, model, "does.not.exist.base_layer.weight") == "does.not.exist.weight"


def test_drafter_drops_base_layer_wholesale():
    """A model with no ``.base_layer`` params (e.g. the MTP drafter) has the
    suffix stripped wholesale from every name, regardless of whether the
    stripped form ultimately exists."""
    model = _FakeModel({"a.weight": torch.empty(0)})
    worker = _make_worker(model)

    assert _resolve(worker, model, "does.not.exist.base_layer.weight") == "does.not.exist.weight"
    assert _resolve(worker, model, "fc.base_layer.weight") == "fc.weight"


# ---------------------------------------------------------------------------
# End-to-end through _update_weights: load_weights receives resolved names.
# ---------------------------------------------------------------------------


def test_update_weights_resolves_names_before_load(monkeypatch):
    # LoRA base-sync phase (peft_config set, base_sync_done=False): the vLLM model
    # is LoRA-wrapped (has ``.base_layer``), so the resolver reconciles incoming
    # names against it. (``peft_config=None`` is the non-LoRA / merge path where the
    # model is never wrapped and the resolver is skipped -- it can't reach here.)
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)
    model = _FakeModel(
        {
            "merger.linear_fc1.weight": torch.empty(0),
            "language_model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.empty(0),
        }
    )
    worker = _make_worker(model)

    weights = [
        ("merger.linear_fc1.base_layer.weight", torch.empty(0)),
        ("language_model.model.layers.0.self_attn.q_proj.base_layer.weight", torch.empty(0)),
    ]

    worker._update_weights(weights, peft_config={"r": 1}, base_sync_done=False)

    assert [name for name, _ in model.loaded] == [
        "merger.linear_fc1.weight",
        "language_model.model.layers.0.self_attn.q_proj.weight",
    ]


def test_lora_adapter_path_skips_normalization():
    """LoRA adapter tensors (peft_config + base_sync_done) keep .base_layer — vLLM expects it."""
    model = _FakeModel({"language_model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.empty(0)})

    added = []

    def _add_lora(request):
        added.append(set(request.lora_tensors))

    worker = _make_worker(model)
    worker.add_lora = _add_lora

    # These are LoRA tensors (lora_A/lora_B), not base weights; the .base_layer here
    # is irrelevant to normalization and must be passed through verbatim.
    weights = [("language_model.model.layers.0.self_attn.q_proj.lora_A.weight", torch.ones(1))]
    worker._update_weights(weights, peft_config={"r": 1}, base_sync_done=True)

    assert added == [{"language_model.model.layers.0.self_attn.q_proj.lora_A.weight"}]


# ---------------------------------------------------------------------------
# Multi-bucket LoRA accumulation: add_lora is called exactly once, with the
# complete adapter, after is_last — never per-bucket.
# ---------------------------------------------------------------------------


class _FakeBucketReceiver:
    """Drives the on_bucket_received callback with a scripted bucket sequence."""

    def __init__(self, buckets):
        # buckets: list of (weights_list, is_last)
        self._buckets = buckets

    def receive_weights(self, on_bucket_received):
        for weights, is_last in self._buckets:
            on_bucket_received(weights, is_last)


def test_update_weights_from_ipc_accumulates_lora_across_buckets(monkeypatch):
    """A LoRA adapter split across two buckets yields one add_lora with all tensors."""
    monkeypatch.setattr(
        _vllm_rollout_utils,
        "BucketedWeightReceiver",
        lambda *a, **k: _FakeBucketReceiver(
            [
                ([("lora.A.weight", torch.ones(1))], False),
                ([("lora.B.weight", torch.zeros(1))], True),
            ]
        ),
    )

    model = _FakeModel({"q.base_layer.weight": torch.empty(0)})

    added = []

    def _add_lora(request):
        added.append(dict(request.lora_tensors))

    worker = _make_worker(model)
    worker.add_lora = _add_lora
    worker.remove_lora = lambda lora_id: None
    worker.device = torch.device("cpu")
    worker.local_rank = 0
    worker._is_nvfp4_packed = False
    worker._get_zmq_handle = lambda: "ipc:///tmp/test-bucketed-lora.sock"

    worker.update_weights_from_ipc(peft_config={"r": 1}, base_sync_done=True)

    # Exactly one add_lora, holding both buckets' tensors (accumulated, not
    # overwritten) with the first bucket's tensor preserved (cloned, not a view
    # into a reused buffer).
    assert len(added) == 1
    assert set(added[0]) == {"lora.A.weight", "lora.B.weight"}
    torch.testing.assert_close(added[0]["lora.A.weight"], torch.ones(1))


def test_update_weights_from_ipc_standard_loads_per_bucket(monkeypatch):
    """Standard (non-LoRA) base sync loads every bucket immediately (no accumulation)."""
    monkeypatch.setattr(
        _vllm_rollout_utils,
        "BucketedWeightReceiver",
        lambda *a, **k: _FakeBucketReceiver(
            [
                ([("q.weight", torch.ones(1))], False),
                ([("k.weight", torch.zeros(1))], True),
            ]
        ),
    )

    model = _FakeModel({"q.weight": torch.empty(0), "k.weight": torch.empty(0)})
    loaded = []
    model.load_weights = lambda weights: loaded.extend(name for name, _ in weights)

    worker = _make_worker(model)
    worker.device = torch.device("cpu")
    worker.local_rank = 0
    worker._is_nvfp4_packed = False
    worker._get_zmq_handle = lambda: "ipc:///tmp/test-bucketed-std.sock"

    # Bypass vLLM's reload lifecycle (needs real vLLM).
    _install_fake_reload(monkeypatch, [])

    worker.update_weights_from_ipc(peft_config=None, base_sync_done=False)

    assert loaded == ["q.weight", "k.weight"]


class _FakeTiedModel:
    """Two qualnames over one shared embedding parameter, as tied models expose."""

    def __init__(self, shared: torch.Tensor, prefix: str = "", mapper=None):
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

        # Bypass __init__: it needs a distributed TP group we do not have here.
        self._embed = object.__new__(VocabParallelEmbedding)
        self._embed.named_parameters = lambda remove_duplicate=False: iter([("weight", shared)])
        self._other = torch.nn.Linear(1, 1)
        self._prefix = prefix
        if mapper is not None:
            self.hf_to_vllm_mapper = mapper

    def named_modules(self, remove_duplicate: bool = False):
        del remove_duplicate
        yield "", self
        yield f"{self._prefix}model.embed_tokens", self._embed
        yield f"{self._prefix}lm_head", self._embed
        yield "other", self._other


def test_tied_embedding_aliases_keeps_first_qualname_canonical():
    """The first traversed qualname wins; later ones are reported as aliases."""
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.patch.reload_patch import tied_embedding_aliases

    model = _FakeTiedModel(torch.zeros(2))

    # model.embed_tokens is reached first, so only lm_head is an alias.
    assert tied_embedding_aliases(model) == {"lm_head.weight"}


def test_drop_tied_alias_updates_removes_only_the_alias():
    """vLLM 0.29 rejects a bucket carrying just the alias, so the alias is dropped."""
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.patch.reload_patch import drop_tied_alias_updates

    model = _FakeTiedModel(torch.zeros(2))
    updates = [("lm_head.weight", torch.ones(2)), ("q.weight", torch.ones(1))]

    assert [name for name, _ in drop_tied_alias_updates(model, updates)] == ["q.weight"]


def test_drop_tied_alias_updates_passes_untied_models_through():
    """No tied embedding means nothing is filtered."""
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.patch.reload_patch import drop_tied_alias_updates

    model = _FakeModel({"q.weight": torch.empty(0)})
    updates = [("q.weight", torch.ones(1)), ("lm_head.weight", torch.ones(2))]

    assert drop_tied_alias_updates(model, updates) == updates


def test_drop_tied_alias_updates_maps_checkpoint_names_before_matching():
    """Wrapped models name the alias differently than the checkpoint does.

    Qwen3.5-VL sends ``lm_head.weight`` for what vLLM calls
    ``language_model.lm_head.weight``; matching raw names misses it and vLLM then
    rejects the bucket.
    """
    pytest.importorskip("vllm")
    from vllm.model_executor.models.utils import WeightsMapper

    from verl.workers.rollout.vllm.patch.reload_patch import drop_tied_alias_updates

    mapper = WeightsMapper(orig_to_new_prefix={"lm_head.": "language_model.lm_head."})
    model = _FakeTiedModel(torch.zeros(2), prefix="language_model.", mapper=mapper)
    updates = [("lm_head.weight", torch.ones(2)), ("q.weight", torch.ones(1))]

    assert [name for name, _ in drop_tied_alias_updates(model, updates)] == ["q.weight"]


# ---------------------------------------------------------------------------
# The standard sync brackets the buckets with vLLM's reload lifecycle, which restores
# the checkpoint layout before the first bucket and post-processes after the last.
# These stub the receiver and the lifecycle, so they run without vLLM.
# ---------------------------------------------------------------------------


def _install_fake_receiver(monkeypatch, buckets):
    monkeypatch.setattr(_vllm_rollout_utils, "BucketedWeightReceiver", lambda *a, **k: _FakeBucketReceiver(buckets))


def _install_fake_reload(monkeypatch, events):
    """Record vLLM's reload lifecycle calls (start_reload / finish_reload)."""
    reload = types.ModuleType("vllm.model_executor.model_loader.reload")
    reload.start_reload = lambda model: events.append("start_reload")
    reload.finish_reload = lambda model, model_config, device: events.append("finish_reload")
    monkeypatch.setitem(sys.modules, reload.__name__, reload)


def _staging_sync_worker(model):
    worker = _make_worker(model)
    worker.device = torch.device("cpu")
    worker.local_rank = 0
    worker._is_nvfp4_packed = False
    worker._get_zmq_handle = lambda: "ipc:///tmp/test-bucketed-moe-staging.sock"
    return worker


def test_standard_sync_loads_between_start_and_finish_reload(monkeypatch):
    """The tensors handed to load_weights are the receiver's views into its reused buffer."""
    events = []
    _install_fake_reload(monkeypatch, events)
    bucket_buffer = torch.zeros(2)
    views = [bucket_buffer[0:1], bucket_buffer[1:2]]
    _install_fake_receiver(monkeypatch, [([("q.weight", views[0])], False), ([("k.weight", views[1])], True)])
    model = _FakeModel({"q.weight": torch.empty(0), "k.weight": torch.empty(0)})
    loaded = []

    def _load(weights):
        for name, tensor in weights:
            events.append(f"load:{name}")
            loaded.append(tensor)

    model.load_weights = _load
    _staging_sync_worker(model).update_weights_from_ipc(peft_config=None, base_sync_done=False)

    assert events == ["start_reload", "load:q.weight", "load:k.weight", "finish_reload"]
    assert [t.data_ptr() for t in loaded] == [v.data_ptr() for v in views]


def test_lora_adapter_sync_skips_the_reload(monkeypatch):
    events = []
    _install_fake_reload(monkeypatch, events)
    _install_fake_receiver(monkeypatch, [([("lora.A.weight", torch.ones(1))], True)])
    worker = _staging_sync_worker(_FakeModel({"q.base_layer.weight": torch.empty(0)}))
    worker.add_lora = lambda request: events.append("add_lora")
    worker.remove_lora = lambda lora_id: None

    worker.update_weights_from_ipc(peft_config={"r": 1}, base_sync_done=True)

    assert events == ["add_lora"]


def test_adapter_sync_runs_model_post_process(monkeypatch):
    """Adapter-only refits still run the model's own post-load processing."""
    monkeypatch.setattr(
        _vllm_rollout_utils,
        "BucketedWeightReceiver",
        lambda *a, **k: _FakeBucketReceiver([([("lora.A.weight", torch.ones(1))], True)]),
    )
    model = _FakeModel({"q.base_layer.weight": torch.empty(0)})
    post_process_calls = []
    model.process_weights_after_loading = lambda: post_process_calls.append(True)
    worker = _make_worker(model)
    worker.add_lora = lambda request: None
    worker.remove_lora = lambda lora_id: None
    worker.device = torch.device("cpu")
    worker._get_zmq_handle = lambda: "ipc:///tmp/test-adapter-post-process.sock"

    worker.update_weights_from_ipc(peft_config={"r": 1}, base_sync_done=True)

    assert post_process_calls == [True]


# ---------------------------------------------------------------------------
# Loader-style-aware ``.base_layer.`` handling: strict inner loaders (DeepseekV2
# ``params_dict[name]``) keep the suffix; flat loaders (``AutoWeightsLoader``) strip it.
# ---------------------------------------------------------------------------


class _FakeStrictInner:
    """Strict inner transformer: its ``load_weights`` does not use ``AutoWeightsLoader``."""

    def load_weights(self, weights):
        params_dict = {}
        return {name for name, _ in weights if params_dict[name] is not None}


class _OuterModel(_FakeModel):
    """Wraps an inner transformer under ``.model`` (the ForCausalLM layout)."""

    def __init__(self, inner, params):
        super().__init__(params)
        self.model = inner


def _strict_outer(params):
    _vllm_utils_real._inner_load_weights_is_strict_cache.clear()
    return _OuterModel(_FakeStrictInner(), params)


def test_strict_child_keeps_base_layer_suffix_only_inside_its_prefix(monkeypatch):
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)
    inner = "model.layers.0.self_attn.q_proj.base_layer.weight"
    sibling = "lm_head.base_layer.weight"
    model = _strict_outer({inner: torch.empty(0), sibling: torch.empty(0)})
    worker = _make_worker(model)
    assert _resolve(worker, model, inner) == inner
    assert _resolve(worker, model, sibling) == "lm_head.weight"


def test_vlm_strict_child_uses_the_mapped_language_model_prefix(monkeypatch):
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)

    class Vlm(_FakeModel):
        language_model = _strict_outer({})

    key = "model.language_model.layers.0.self_attn.q_proj.base_layer.weight"
    live = "language_model.model.layers.0.self_attn.q_proj.base_layer.weight"
    sibling = "language_model.lm_head.base_layer.weight"
    model = Vlm(
        {live: torch.empty(0), sibling: torch.empty(0)},
        mapper=_FakeMapper({"model.language_model.": "language_model.model."}),
    )
    worker = _make_worker(model)
    assert _resolve(worker, model, key) == key
    assert _resolve(worker, model, sibling) == "language_model.lm_head.weight"


def test_strict_root_keeps_top_level_base_layer_suffix(monkeypatch):
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)

    class StrictRoot(_FakeStrictInner, _FakeModel):
        pass

    name = "lm_head.base_layer.weight"
    model = StrictRoot({name: torch.empty(0)})
    assert _resolve(_make_worker(model), model, name) == name


def test_strict_drafter_keeps_unqualified_main_model_weight_names(monkeypatch):
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)

    class StrictDrafter(_FakeStrictInner, _FakeModel):
        pass

    model = StrictDrafter({"model.layers.0.mtp_block.weight": torch.empty(0)})
    worker = _make_worker(model)
    for name in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
        assert _resolve(worker, model, name) == name


def test_strict_loader_non_lora_param_on_wrapped_module_re_suffixed(monkeypatch):
    """DSV4 router params (``gate.tid2eid``) move under ``.base_layer.`` once the router is wrapped."""
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", False)
    live_tid = "model.layers.0.mlp.gate.base_layer.tid2eid"
    live_bias = "model.layers.0.mlp.gate.base_layer.e_score_correction_bias"
    model = _strict_outer({live_tid: torch.empty(0), live_bias: torch.empty(0)})
    worker = _make_worker(model)
    assert _resolve(worker, model, "model.layers.0.mlp.gate.tid2eid") == live_tid
    assert _resolve(worker, model, "model.layers.0.mlp.gate.e_score_correction_bias") == live_bias


def test_strict_loader_multi_segment_shard_strips_to_unfused_leaf(monkeypatch):
    """DSV4 ``compressor.fused_wkv_wgate`` is not LoRA-wrapped: its multi-segment shards lose the suffix."""
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_LOAD_WEIGHTS", True)
    model = _strict_outer({"model.layers.0.attn.compressor.fused_wkv_wgate.weight": torch.empty(0)})
    model.packed_modules_mapping = {"compressor.fused_wkv_wgate": ["compressor.wkv", "compressor.wgate"]}
    worker = _make_worker(model)
    for shard in ("wkv", "wgate"):
        name = f"model.layers.0.attn.compressor.{shard}.base_layer.weight"
        assert _resolve(worker, model, name) == f"model.layers.0.attn.compressor.{shard}.weight"


def test_per_expert_leaf_routed_through_base_layer(monkeypatch):
    """With vLLM's ``lora_base_layer_prefix``, per-expert leaves take the ``<proj>.base_layer.<leaf>`` form."""
    monkeypatch.setattr(_vllm_utils_real, "_HAS_LORA_BASE_LAYER_PREFIX", True)
    model = _FakeModel({"model.layers.0.mlp.experts.base_layer.routed_experts.w13_weight": torch.empty(0)})
    worker = _make_worker(model)
    suffixed = "model.layers.0.mlp.experts.0.gate_proj.base_layer.weight"
    assert _resolve(worker, model, suffixed) == suffixed
    assert _resolve(worker, model, "model.layers.0.mlp.experts.0.gate_proj.weight") == suffixed


def test_lora_base_normalizer_preserves_unqualified_deepseek_head_names():
    names = ("hc_head_fn", "hc_head_base", "hc_head_scale")
    weights = [(name, torch.ones(2, dtype=torch.float32)) for name in names]
    model = _FakeModel(
        {f"model.{name}": torch.empty_like(tensor) for name, tensor in weights},
        mapper=_FakeMapper({"hc_head": "model.hc_head"}),
    )
    normalizer = _vllm_utils_real.LoRABaseWeightNormalizer(model, (32, 32))

    normalized = normalizer.normalize(weights)

    normalizer.validate_complete()
    assert [name for name, _ in normalized] == list(names)
    assert all(actual is original for (_, actual), (_, original) in zip(normalized, weights, strict=True))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("block_shape", [(128, 128), (32, 32), (32, 64)])
@pytest.mark.parametrize("scale_first", [False, True])
def test_fp8_lora_base_sync_preserves_values_across_reused_buckets(dtype, block_shape, scale_first):
    model = _FakeModel({"proj.weight": torch.empty((81, 61), dtype=dtype)})
    normalizer = _vllm_utils_real.LoRABaseWeightNormalizer(model, block_shape)
    rows, cols = 81, 61
    scale_rows = (rows + block_shape[0] - 1) // block_shape[0]
    scale_cols = (cols + block_shape[1] - 1) // block_shape[1]
    scales = torch.arange(1, scale_rows * scale_cols + 1).reshape(scale_rows, scale_cols).float()
    expanded = scales.repeat_interleave(block_shape[0], 0).repeat_interleave(block_shape[1], 1)[:rows, :cols]
    weight = torch.full((rows, cols), 2.0, dtype=torch.float8_e4m3fn)
    updates = [("proj.weight", weight), ("proj.weight_scale_inv", scales)]
    if scale_first:
        updates.reverse()

    assert normalizer.normalize(updates[:1]) == []
    updates[0][1].fill_(4.0)
    normalized = normalizer.normalize(updates[1:])
    normalizer.validate_complete()

    assert [name for name, _ in normalized] == ["proj.weight"]
    torch.testing.assert_close(normalized[0][1], (2 * expanded).to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("live_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_dsv41_native_fp8_scale_when_live_projection_is_quantized_or_float(live_dtype):
    from verl.workers.qat.compressed_tensors import Fp8ConfigWeightQuantizer

    prefix = "layers.0.attn.wq_a"
    model = _FakeModel({f"{prefix}.weight": torch.empty(64, 96, dtype=live_dtype)})
    model.model_type = "deepseek_v41"
    config = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32]}
    quantizer = Fp8ConfigWeightQuantizer(config, model_types=[model.model_type])
    blocks = torch.tensor([[1, 2, 4], [8, 16, 32]], dtype=torch.bfloat16)
    updates = list(
        quantizer(
            [
                (f"{prefix}.weight", torch.ones(64, 96, dtype=torch.float8_e4m3fn)),
                (f"{prefix}.scale", blocks.to(torch.float8_e8m0fnu)),
            ]
        )
    )
    normalizer = _vllm_utils_real.LoRABaseWeightNormalizer(model, (32, 32))

    normalized = normalizer.normalize(updates)
    normalizer.validate_complete()

    if live_dtype is torch.bfloat16:
        assert [name for name, _ in normalized] == [f"{prefix}.weight"]
        torch.testing.assert_close(normalized[0][1], blocks.repeat_interleave(32, 0).repeat_interleave(32, 1))
    else:
        assert [name for name, _ in normalized] == [f"{prefix}.weight", f"{prefix}.scale"]
        assert all(actual is original for (_, actual), (_, original) in zip(normalized, updates, strict=True))


@pytest.mark.parametrize("live_dtype", [torch.bfloat16, torch.int8])
def test_lora_base_sync_keeps_scales_only_for_quantized_packed_weights(live_dtype):
    model = _FakeModel(
        {"layers.0.qkv_proj.base_layer.weight": torch.empty(2, 2, dtype=live_dtype)},
        packed={"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
    )
    normalizer = _vllm_utils_real.LoRABaseWeightNormalizer(model, (32, 32))
    scale = ("layers.0.q_proj.weight_scale", torch.full((1, 1), 3.0))

    normalized = normalizer.normalize([scale])

    normalizer.validate_complete()
    if live_dtype is torch.int8:
        assert normalized == [scale]
    else:
        assert normalized == []


def test_quantized_lora_base_sync_finishes_native_reload_before_report_and_retry(monkeypatch):
    events = []
    _install_fake_reload(monkeypatch, events)
    monkeypatch.setattr(_vllm_rollout_utils, "is_quantized_model", lambda _: True)
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.vllm.patch.lora_patch", _vllm_utils_real)
    model = _FakeModel({"proj.weight": torch.empty(2, 2, dtype=torch.bfloat16)})
    model.loaded = []
    worker = _staging_sync_worker(model)
    worker.model_runner.vllm_config.quant_config = types.SimpleNamespace(weight_block_size=(32, 32))
    weight = ("proj.weight", torch.full((2, 2), 2.0, dtype=torch.float8_e4m3fn))
    scale = ("proj.weight_scale_inv", torch.full((1, 1), 3.0))
    _install_fake_receiver(monkeypatch, [([weight], True)])

    with pytest.raises(ValueError, match="Incomplete FP8.*proj.weight"):
        worker.update_weights_from_ipc(peft_config={"r": 1})
    assert events == ["start_reload", "finish_reload"]
    assert model.loaded == []

    _install_fake_receiver(monkeypatch, [([scale], False), ([weight], True)])
    worker.update_weights_from_ipc(peft_config={"r": 1})

    assert events == ["start_reload", "finish_reload"] * 2
    assert [name for name, _ in model.loaded] == ["proj.weight"]
    torch.testing.assert_close(model.loaded[0][1], torch.full((2, 2), 6.0, dtype=torch.bfloat16))
