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

import asyncio
import concurrent.futures
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from verl.checkpoint_engine import CheckpointEngineManager
from verl.checkpoint_engine import base as checkpoint_engine_base
from verl.checkpoint_engine.base import CheckpointEngineWorker
from verl.workers.config import RolloutConfig
from verl.workers.rollout.replica import RolloutMode, collect_rollout_pool_targets, prefix_cache_salt

ROOT = Path(__file__).resolve().parents[4]


class _Request:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Serializer:
    @staticmethod
    def serialize(_obj):
        return b"serialized"


def _module(name: str, **attrs) -> ModuleType:
    module = ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    return module


def _install_sglang_stubs(monkeypatch):
    """Load SGLang-aware modules on CPU without importing the GPU engine."""
    io = _module(
        "sglang.srt.managers.io_struct",
        ContinueGenerationReqInput=_Request,
        GenerateReqInput=_Request,
        PauseGenerationReqInput=_Request,
        ProfileReq=_Request,
        ReleaseMemoryOccupationReqInput=_Request,
        ResumeMemoryOccupationReqInput=_Request,
        UpdateWeightsFromTensorReqInput=_Request,
    )
    http = _module(
        "sglang.srt.entrypoints.http_server",
        Engine=type("Engine", (), {}),
        ServerArgs=type("ServerArgs", (), {}),
        _GlobalState=object,
        app=object(),
        launch_server=lambda *args, **kwargs: None,
        set_global_state=lambda *args, **kwargs: None,
    )
    utils = _module(
        "sglang.srt.utils",
        MultiprocessingSerializer=_Serializer,
        kill_process_tree=lambda *_args, **_kwargs: None,
    )
    utils.patch_torch = _module("sglang.srt.utils.patch_torch", monkey_patch_torch_reductions=lambda: None)
    utils.auth = _module(
        "sglang.srt.utils.auth",
        admin_auth_headers=lambda *_args, **_kwargs: {},
        bearer_auth_headers=lambda *_args, **_kwargs: {},
    )
    engine_base = _module("sglang.srt.entrypoints.EngineBase", EngineBase=object)
    engine = _module("sglang.srt.entrypoints.engine")
    entrypoints = _module("sglang.srt.entrypoints", engine=engine, EngineBase=engine_base, http_server=http)
    tokenizer_manager = _module("sglang.srt.managers.tokenizer_manager", ServerStatus=object)
    managers = _module("sglang.srt.managers", io_struct=io, tokenizer_manager=tokenizer_manager)
    model_runner_components = _module(
        "sglang.srt.model_executor.model_runner_components",
        weight_updater=_module(
            "sglang.srt.model_executor.model_runner_components.weight_updater",
            LocalSerializedTensor=lambda values: SimpleNamespace(values=values),
        ),
    )
    srt = _module(
        "sglang.srt",
        entrypoints=entrypoints,
        managers=managers,
        model_executor=_module(
            "sglang.srt.model_executor",
            model_runner_components=model_runner_components,
        ),
        utils=utils,
    )
    sglang = _module("sglang", srt=srt)
    modules = {
        "sglang": sglang,
        "sglang.srt": srt,
        "sglang.srt.entrypoints": entrypoints,
        "sglang.srt.entrypoints.EngineBase": engine_base,
        "sglang.srt.entrypoints.engine": engine,
        "sglang.srt.entrypoints.http_server": http,
        "sglang.srt.managers": managers,
        "sglang.srt.managers.io_struct": io,
        "sglang.srt.managers.tokenizer_manager": tokenizer_manager,
        "sglang.srt.model_executor": srt.model_executor,
        "sglang.srt.model_executor.model_runner_components": model_runner_components,
        "sglang.srt.model_executor.model_runner_components.weight_updater": (model_runner_components.weight_updater),
        "sglang.srt.utils": utils,
        "sglang.srt.utils.auth": utils.auth,
        "sglang.srt.utils.patch_torch": utils.patch_torch,
        "sglang.srt.server_args": _module("sglang.srt.server_args", ServerArgs=http.ServerArgs),
        "sglang.srt.weight_sync": _module("sglang.srt.weight_sync"),
        "sglang.srt.weight_sync.utils": _module(
            "sglang.srt.weight_sync.utils",
            _preprocess_tensor_for_update_weights=lambda tensor: tensor,
            update_weights=lambda *_args, **_kwargs: None,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.rollout.sglang.http_server_engine",
        _module("verl.workers.rollout.sglang.http_server_engine", AsyncHttpServerAdapter=object),
    )


def _load_isolated(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sglang_modules(monkeypatch):
    _install_sglang_stubs(monkeypatch)
    rollout = _load_isolated("_verl_test_preserve_rollout", "verl/workers/rollout/sglang/sglang_rollout.py")
    server = _load_isolated("_verl_test_preserve_server", "verl/workers/rollout/sglang/async_sglang_server.py")
    monkeypatch.setattr(server.ray, "get_runtime_context", lambda: SimpleNamespace(get_actor_name=lambda: "test"))
    monkeypatch.setitem(sys.modules, rollout.__name__, rollout)
    monkeypatch.setitem(sys.modules, server.__name__, server)
    return SimpleNamespace(rollout=rollout, server=server)


def _config(**overrides):
    config = SimpleNamespace(
        name="sglang",
        preserve_kv_cache=True,
        prefix_cache_mode="versioned",
        enable_prefix_caching=True,
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        disaggregation=SimpleNamespace(enabled=False),
        quantization=SimpleNamespace(enabled=False, linear=None, moe=None, config_file=None),
        engine_kwargs={"sglang": {}},
        mtp=SimpleNamespace(enable=False),
        checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=4, backend="nccl"),
    )
    config.__dict__.update(overrides)
    return config


def _model():
    return SimpleNamespace(
        lora_rank=0,
        lora={},
        hf_config=SimpleNamespace(quantization_config=None, model_type="qwen2"),
    )


def test_preserve_config_is_opt_in_and_validated():
    assert RolloutConfig().preserve_kv_cache is False
    assert RolloutConfig().prefix_cache_mode == "versioned"
    config = RolloutConfig(
        name="sglang", preserve_kv_cache=True, prefix_cache_mode="versioned", prefix_cache_namespace="run"
    )
    assert prefix_cache_salt(config, 3) == "run:3"
    assert (
        prefix_cache_salt(
            RolloutConfig(
                name="sglang", preserve_kv_cache=True, prefix_cache_mode="shared", prefix_cache_namespace="run"
            ),
            3,
        )
        is None
    )
    assert (
        prefix_cache_salt(
            RolloutConfig(
                name="sglang",
                preserve_kv_cache=True,
                prefix_cache_mode="shared",
                prefix_cache_namespace="run",
                external_kv_cache_invalidation="salt",
            ),
            3,
        )
        == "run:3"
    )

    with pytest.raises(ValueError, match="prefix_cache_mode"):
        RolloutConfig(name="sglang", prefix_cache_mode="invalid")
    with pytest.raises(ValueError, match="requires rollout.name='sglang'"):
        RolloutConfig(name="vllm", preserve_kv_cache=True)


class _Mesh:
    def __init__(self, size: int):
        self._size = size

    def size(self):
        return (self._size,)

    def tolist(self):
        return list(range(self._size))


class _Group:
    def __init__(self, rank: int, size: int):
        self._rank = rank
        self.mesh = _Mesh(size)

    def get_local_rank(self):
        return self._rank

    def get_group(self):
        return "infer_tp"


class _DeviceMesh(dict):
    def __init__(self, rank=0, size=1):
        super().__init__(infer_tp=_Group(rank, size))


class _Engine:
    def __init__(self, calls, fail=None):
        self.calls = calls
        self.fail = fail
        self.session_open = False

    async def begin_weight_update(self):
        self.calls.append("begin")
        if self.fail == "begin":
            raise RuntimeError("begin failed")
        if self.session_open:
            raise RuntimeError("a weight-update session is already open")
        self.session_open = True
        return {"success": True}

    async def update_weights_from_tensor(self, req):
        self.calls.append("update")
        self.calls.append(req)
        if self.fail == "update":
            raise RuntimeError("update failed")
        return {"success": True}

    async def end_weight_update(self):
        self.calls.append("end")
        if not self.session_open:
            raise RuntimeError("no weight-update session is open")
        self.session_open = False
        return {"success": True}

    async def flush_cache(self):
        self.calls.append("flush")
        return {}


class _Remote:
    def __init__(self, calls):
        self.calls = calls

    async def remote(self, global_steps):
        self.calls.append(("set_global_steps", global_steps))


def _adapter(module, monkeypatch, rank=0, fail=None):
    calls = []
    adapter = object.__new__(module.ServerAdapter)
    adapter.config = _config()
    adapter.model_config = _model()
    adapter.device_mesh = _DeviceMesh(rank=rank)
    adapter._engine = _Engine(calls, fail=fail)
    adapter.server_actor = SimpleNamespace(set_global_steps=_Remote(calls))

    async def init():
        return None

    adapter._init_server_adapter = init
    monkeypatch.setattr(module, "_to_ipc_device", lambda tensor: tensor)
    monkeypatch.setattr(
        module.torch.distributed,
        "gather_object",
        lambda obj, object_gather_list=None, **_kwargs: object_gather_list.__setitem__(0, obj),
    )
    monkeypatch.setattr(
        module.torch.distributed,
        "broadcast_object_list",
        lambda _outcome, **_kwargs: None,
    )
    return adapter, calls


@pytest.mark.asyncio
async def test_preserved_update_uses_no_flush_or_abort_and_publishes_version(sglang_modules, monkeypatch):
    adapter, calls = _adapter(sglang_modules.rollout, monkeypatch)
    await adapter.update_weights([("weight", torch.tensor([1.0]))], global_steps=4, preserve_kv_cache=True)
    updates = [call for call in calls if isinstance(call, _Request)]
    assert [call for call in calls if isinstance(call, str)] == ["begin", "update", "end"]
    assert ("set_global_steps", 4) in calls
    assert len(updates) == 1
    assert updates[0].flush_cache is False
    assert updates[0].abort_all_requests is False
    assert "flush" not in calls
    assert adapter._engine.session_open is False


@pytest.mark.asyncio
async def test_leader_failure_drains_weights_closes_session_and_can_retry(sglang_modules, monkeypatch):
    adapter, calls = _adapter(sglang_modules.rollout, monkeypatch, fail="update")
    adapter.config.checkpoint_engine.update_weights_bucket_megabytes = 1
    drained = False

    async def multi_bucket_weights():
        nonlocal drained
        yield "w1", torch.zeros(300_000, dtype=torch.float32)  # > 1 MiB -> bucket 1
        yield "w2", torch.zeros(300_000, dtype=torch.float32)  # > 1 MiB -> bucket 2
        drained = True

    with pytest.raises(RuntimeError, match="failed during preserved weight update"):
        await adapter.update_weights(multi_bucket_weights(), global_steps=4, preserve_kv_cache=True)
    assert drained is True
    assert [call for call in calls if isinstance(call, str)] == ["begin", "update", "end"]
    assert adapter._engine.session_open is False
    assert not any(isinstance(call, tuple) and call[0] == "set_global_steps" for call in calls)

    adapter._engine.fail = None
    await adapter.update_weights([("weight", torch.tensor([1.0]))], global_steps=5, preserve_kv_cache=True)
    assert adapter._engine.session_open is False
    assert ("set_global_steps", 5) in calls


@pytest.mark.asyncio
async def test_nonleader_receives_broadcast_failure_without_calling_engine(sglang_modules, monkeypatch):
    adapter, calls = _adapter(sglang_modules.rollout, monkeypatch, rank=1)

    def broadcast(outcome, **_kwargs):
        outcome[:] = [False, "leader failed"]

    monkeypatch.setattr(sglang_modules.rollout.torch.distributed, "broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match="failed during preserved weight update"):
        await adapter.update_weights([("weight", torch.tensor([1.0]))], global_steps=4, preserve_kv_cache=True)
    assert calls == []


@pytest.mark.parametrize(
    "kind,match",
    [
        ("wire", "named_tensors"),
        ("lora", "LoRA"),
        ("quant", "quantized"),
        ("dp", "DP1/PP1"),
        ("pp", "DP1/PP1"),
        ("pd", "DP1/PP1"),
        ("mtp", "speculative or MTP"),
        ("speculative", "speculative or MTP"),
        ("delta", "delta"),
    ],
)
def test_preserved_update_rejects_unsupported_modes(sglang_modules, monkeypatch, kind, match):
    adapter, _ = _adapter(sglang_modules.rollout, monkeypatch)
    wire_format = "named_tensors"
    peft_config = None
    if kind == "wire":
        wire_format = "delta_flush"
    elif kind == "lora":
        adapter.model_config.lora_rank = 8
    elif kind == "quant":
        adapter.config.quantization.enabled = True
    elif kind == "dp":
        adapter.config.data_parallel_size = 2
    elif kind == "pp":
        adapter.config.pipeline_model_parallel_size = 2
    elif kind == "pd":
        adapter.config.disaggregation.enabled = True
    elif kind == "mtp":
        adapter.config.mtp.enable = True
    elif kind == "speculative":
        adapter.config.engine_kwargs["sglang"]["speculative_algorithm"] = "eagle"
    elif kind == "delta":
        adapter.config.checkpoint_engine.backend = "delta_sharded"
    with pytest.raises(ValueError, match=match):
        adapter._validate_preserved_weight_update(wire_format, peft_config)


@pytest.mark.parametrize(
    "kind",
    [
        "dp",
        "pp",
        "quant",
        "hf_quant",
        "lora",
        "mtp",
        "speculative",
        "pd",
        "multimodal",
        "delta",
        "kw_dp",
        "kw_pp",
        "kw_tp",
        "kw_lora",
        "kw_lora_paths",
        "kw_multimodal",
    ],
)
def test_replica_capability_rejects_unsupported_modes(sglang_modules, kind):
    replica = object.__new__(sglang_modules.server.SGLangReplica)
    replica.config = _config()
    replica.model_config = _model()
    replica.is_multimodal = False
    replica.is_quantized = False
    assert replica.supports_preserved_weight_updates is True
    if kind == "dp":
        replica.config.data_parallel_size = 2
    elif kind == "pp":
        replica.config.pipeline_model_parallel_size = 2
    elif kind == "quant":
        replica.config.quantization.enabled = True
    elif kind == "hf_quant":
        replica.model_config.hf_config.quantization_config = {"quant_method": "fp8"}
    elif kind == "lora":
        replica.model_config.lora = {"rank": 8}
    elif kind == "mtp":
        replica.config.mtp.enable = True
    elif kind == "speculative":
        replica.config.engine_kwargs["sglang"]["speculative_algorithm"] = "eagle"
    elif kind == "pd":
        replica.config.disaggregation.enabled = True
    elif kind == "multimodal":
        replica.is_multimodal = True
    elif kind == "delta":
        replica.config.checkpoint_engine.backend = "delta_sharded"
    elif kind == "kw_dp":
        replica.config.engine_kwargs["sglang"]["dp_size"] = 2
    elif kind == "kw_pp":
        replica.config.engine_kwargs["sglang"]["pp_size"] = 2
    elif kind == "kw_tp":
        replica.config.engine_kwargs["sglang"]["tp_size"] = 2
    elif kind == "kw_lora":
        replica.config.engine_kwargs["sglang"]["enable_lora"] = True
    elif kind == "kw_lora_paths":
        replica.config.engine_kwargs["sglang"]["lora_paths"] = ["adapter"]
    elif kind == "kw_multimodal":
        replica.config.engine_kwargs["sglang"]["enable_multimodal"] = True
    assert replica.supports_preserved_weight_updates is False


def test_replica_capability_accepts_omegaconf_model_config_without_hf_config(sglang_modules):
    from omegaconf import OmegaConf

    from verl.workers.rollout.replica import RolloutMode, collect_rollout_pool_targets

    replica = object.__new__(sglang_modules.server.SGLangReplica)
    replica.config = _config()
    replica.config.external_kv_cache_invalidation = "reset"
    replica.model_config = OmegaConf.create({"path": "/tmp/model", "lora_rank": 0, "lora": {"rank": 0}})
    OmegaConf.set_struct(replica.model_config, True)
    replica.rollout_mode = RolloutMode.STANDALONE
    replica.workers = ["w0"]
    replica.servers = ["s0"]
    replica.world_size = 1
    replica.is_multimodal = False
    replica.is_quantized = False
    assert replica.supports_preserved_weight_updates is True
    assert collect_rollout_pool_targets([replica]).preserve_kv_cache is True
    replica.is_quantized = True
    assert replica.supports_preserved_weight_updates is False
    assert collect_rollout_pool_targets([replica]).preserve_kv_cache is False


@pytest.mark.asyncio
async def test_sglang_pause_generation_is_in_place(sglang_modules):
    server = object.__new__(sglang_modules.server.SGLangHttpServer)
    server.node_rank = 0
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    modes = []

    class UpdateLock:
        async def acquire_writer(self):
            raise AssertionError("in-place pause must not wait on model_update_lock.acquire_writer()")

        async def release_writer(self):
            raise AssertionError("in-place resume must not touch model_update_lock.release_writer()")

    async def pause(req):
        modes.append(req.mode)

    async def resume(_req):
        return None

    server.tokenizer_manager = SimpleNamespace(
        pause_generation=pause,
        continue_generation=resume,
        model_update_lock=UpdateLock(),
    )
    await server.pause_generation()
    assert modes == ["in_place"]
    assert not server._generation_allowed.is_set()
    await server.resume_generation()
    assert server._generation_allowed.is_set()


def _generate_server(server_module, mode="versioned", wait_before_dispatch=False):
    server = object.__new__(server_module.SGLangHttpServer)
    server._disaggregation_role = "null"
    server._default_stop_token_ids = ()
    server._topk_budget_warnings = set()
    server._topk_coverage_warnings = set()
    server.config = server_module.RolloutConfig(
        name="sglang",
        preserve_kv_cache=True,
        prefix_cache_mode=mode,
        prefix_cache_namespace="run",
        max_model_len=64,
    )
    server.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(vocab_size=8, model_type="qwen2"), lora={}, lora_rank=0, processor=None
    )
    server.global_steps = 1
    server._generation_allowed = asyncio.Event()
    server._generation_allowed.set()
    server._preserve_dispatch_hook_installed = False
    server._tracked_dispatch_rids = set()
    server._dispatch_global_steps = {}
    server._dispatch_cache_salts = {}
    started = asyncio.Event()
    release = asyncio.Event()

    class TokenizerManager:
        def __init__(self):
            self.dispatched = []
            self.entered = asyncio.Event()
            self.dispatch_gate = asyncio.Event()
            if not wait_before_dispatch:
                self.dispatch_gate.set()

        async def _send_one_request(self, tokenized_obj):
            self.dispatched.append(tokenized_obj)

        async def _send_batch_request(self, tokenized_objs):
            self.dispatched.extend(tokenized_objs)

        async def generate_request(self, request, _):
            self.entered.set()
            await self.dispatch_gate.wait()
            await self._send_one_request(
                SimpleNamespace(rid=request.rid, cache_salt=getattr(request, "cache_salt", None))
            )
            started.set()
            await release.wait()
            yield {"output_ids": [7], "meta_info": {"finish_reason": {"type": "stop"}}}

    server.tokenizer_manager = TokenizerManager()
    server._install_preserve_dispatch_hook()
    return server, started, release, server.tokenizer_manager


@pytest.mark.asyncio
async def test_generate_records_weight_versions_across_a_preserved_update(sglang_modules):
    server, started, release, tokenizer = _generate_server(sglang_modules.server)
    task = asyncio.create_task(server.generate([1, 2, 3], {"max_tokens": 2}, "rid"))
    await started.wait()
    server.global_steps = 2
    release.set()
    output = await task
    assert tokenizer.dispatched[0].cache_salt == "run:1"
    assert output.extra_fields["cache_salt"] == "run:1"
    assert output.extra_fields["min_global_steps"] == 1
    assert output.extra_fields["max_global_steps"] == 2


@pytest.mark.asyncio
async def test_generate_shared_mode_does_not_salt_requests(sglang_modules):
    server, _started, release, tokenizer = _generate_server(sglang_modules.server, mode="shared")
    release.set()
    output = await server.generate([1, 2, 3], {"max_tokens": 2}, "rid")
    assert tokenizer.dispatched[0].cache_salt is None
    assert "cache_salt" not in output.extra_fields
    assert output.extra_fields["min_global_steps"] == 1


@pytest.mark.asyncio
async def test_generate_assigns_version_after_tokenizer_pause_gate(sglang_modules):
    server, _started, release, tokenizer = _generate_server(sglang_modules.server, wait_before_dispatch=True)
    task = asyncio.create_task(server.generate([1, 2, 3], {"max_tokens": 2}, "rid"))
    await asyncio.wait_for(tokenizer.entered.wait(), timeout=1)
    assert tokenizer.dispatched == []

    # The request already passed verl's gate, then waited at SGLang's native pause gate.
    server.global_steps = 2
    tokenizer.dispatch_gate.set()
    release.set()
    output = await task
    assert tokenizer.dispatched[0].cache_salt == "run:2"
    assert output.extra_fields["cache_salt"] == "run:2"
    assert output.extra_fields["min_global_steps"] == 2
    assert output.extra_fields["max_global_steps"] == 2

    # Multi-turn / retry calls carry the first turn's salt across weight updates.
    carried = await server.generate([1, 2, 3], {"max_tokens": 2}, "rid-2", cache_salt="run:1")
    assert tokenizer.dispatched[-1].cache_salt == "run:1"
    assert carried.extra_fields["cache_salt"] == "run:1"

    # Direct HTTP requests (single & batch) receive versioned salt without leaking tracking dicts.
    http_obj = SimpleNamespace(rid="http-single")
    await tokenizer._send_one_request(http_obj)
    assert http_obj.cache_salt == "run:2"
    batch_items = [SimpleNamespace(rid="http-b0"), SimpleNamespace(rid="http-b1")]
    await tokenizer._send_batch_request(batch_items)
    assert [item.cache_salt for item in batch_items] == ["run:2", "run:2"]
    assert server._dispatch_global_steps == {}
    assert server._dispatch_cache_salts == {}


class _Replica:
    def __init__(self, eligible: bool):
        self.config = _config(
            external_kv_cache_invalidation="reset",
            free_cache_engine=True,
        )
        self.rollout_mode = RolloutMode.STANDALONE
        self.supports_preserved_weight_updates = eligible
        self.workers = ["worker"]
        self.servers = [object()]
        self.world_size = 1
        self.calls = []

    async def pause_generation(self):
        self.calls.append("pause")

    async def abort_all_requests(self, reject_request=False):
        self.calls.append("abort")

    async def release_kv_cache(self):
        self.calls.append("release_kv")

    async def resume_kv_cache(self):
        self.calls.append("resume_kv")

    async def resume_generation(self):
        self.calls.append("resume_gen")


class _ActorWG:
    world_size = 1

    def __init__(self):
        self.calls = []

    def update_weights(self, global_steps, mode):
        self.calls.append(("publish", global_steps, mode))
        return ["published"]

    def execute_checkpoint_engine(self, methods):
        self.calls.append(("actor_finalize", methods))
        return [asyncio.sleep(0)]


class _Backend:
    support_publish_weights = False


class _PublishingBackend:
    support_publish_weights = True


def _manager(replica):
    manager = object.__new__(CheckpointEngineManager)
    manager.backend = "nccl"
    manager.backend_cls = _Backend
    manager.actor_wg = _ActorWG()
    manager.replicas = [replica]
    manager._rollout = None
    manager._update_ticket = None
    manager._weights_dirty = False
    manager._applied_global_steps = None
    manager._background_loop = object()
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize("eligible", [True, False])
async def test_manager_selects_pause_or_abort_before_weight_update(monkeypatch, eligible):
    replica = _Replica(eligible)
    manager = _manager(replica)
    events = []

    class FakeWorkerGroup:
        def __init__(self, **_kwargs):
            events.append("group")

        def fetch_rollout_layout(self):
            events.append("layout")

    def record_commit(**kwargs):
        events.append(("commit", kwargs["preserve_kv_cache"]))
        return asyncio.sleep(0)

    def schedule(coro, _loop):
        coro.close()
        return concurrent.futures.Future()

    monkeypatch.setattr(checkpoint_engine_base, "RayWorkerGroup", FakeWorkerGroup)
    monkeypatch.setattr(checkpoint_engine_base.asyncio, "run_coroutine_threadsafe", schedule)
    manager.build_process_group = lambda _rollout: events.append("build")
    manager._commit_update = record_commit

    ticket = await manager.submit_update(global_steps=3)
    assert ticket.trainer_published == ["published"]
    expected_quiesce = ["pause"] if eligible else ["abort", "release_kv"]
    assert replica.calls == expected_quiesce
    assert events == ["group", "build", "layout", ("commit", eligible)]


@pytest.mark.asyncio
async def test_manager_uses_pause_through_the_rollout_pool_handle(monkeypatch):
    replica = _Replica(True)
    calls = []

    class Remote:
        def __init__(self, fn):
            self.fn = fn

        def remote(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

    pool = SimpleNamespace()

    async def targets(name):
        calls.append(("targets", name))
        return collect_rollout_pool_targets([replica])

    async def pause(name):
        calls.append(("pause", name))
        await replica.pause_generation()

    pool.get_pool_weight_transfer_targets = Remote(targets)
    pool.pause_generation_pool = Remote(pause)

    manager = _manager(replica)
    manager.replicas = None
    manager._rollout = checkpoint_engine_base.RolloutPoolHandle(pool, "standalone")
    events = []

    class FakeWorkerGroup:
        def __init__(self, **_kwargs):
            pass

        def fetch_rollout_layout(self):
            pass

    def record_commit(**kwargs):
        events.append(kwargs["preserve_kv_cache"])
        return asyncio.sleep(0)

    def schedule(coro, _loop):
        coro.close()
        return concurrent.futures.Future()

    monkeypatch.setattr(checkpoint_engine_base, "RayWorkerGroup", FakeWorkerGroup)
    monkeypatch.setattr(checkpoint_engine_base.asyncio, "run_coroutine_threadsafe", schedule)
    manager.build_process_group = lambda _rollout: None
    manager._commit_update = record_commit

    await manager.submit_update(global_steps=3)
    assert calls == [("targets", "standalone"), ("pause", "standalone")]
    assert replica.calls == ["pause"]
    assert events == [True]


class _RolloutGroup:
    world_size = 1

    def __init__(self, calls, fail=False):
        self.calls = calls
        self.fail = fail

    def update_weights(self, **kwargs):
        self.calls.append(("update", kwargs))
        if self.fail:

            async def fail_async():
                raise RuntimeError("weight update failed")

            return [fail_async()]
        return [asyncio.sleep(0)]

    def execute_checkpoint_engine(self, methods):
        self.calls.append(("finalize", methods))
        return [asyncio.sleep(0)]


@pytest.mark.asyncio
async def test_manager_preserves_generation_when_commit_fails():
    replica = _Replica(True)
    manager = _manager(replica)
    manager.backend_cls = _PublishingBackend
    manager.actor_wg.calls.clear()
    calls = []
    rollout = _RolloutGroup(calls, fail=True)
    with pytest.raises(RuntimeError, match="weight update failed"):
        await manager._commit_update(
            rollout=rollout,
            trainer_published=[asyncio.sleep(0)],
            global_steps=5,
            preserve_kv_cache=True,
        )
    assert replica.calls == ["pause"]
    assert manager._weights_dirty is True
    assert manager._applied_global_steps is None
    assert calls == [("update", {"global_steps": 5, "preserve_kv_cache": True})]
    with pytest.raises(RuntimeError, match="weights are mixed"):
        await CheckpointEngineManager.resume_generation_replicas.__wrapped__(manager)


@pytest.mark.asyncio
async def test_manager_preserved_commit_skips_kv_resume_and_default_keeps_it():
    for preserve in (True, False):
        replica = _Replica(True)
        manager = _manager(replica)
        manager.backend_cls = _PublishingBackend
        calls = []
        rollout = _RolloutGroup(calls)
        await manager._commit_update(
            rollout=rollout,
            trainer_published=[asyncio.sleep(0)],
            global_steps=6,
            preserve_kv_cache=preserve,
        )
        assert manager._weights_dirty is False
        assert manager._applied_global_steps == 6
        assert replica.calls == (
            ["pause", "resume_gen"] if preserve else ["abort", "release_kv", "resume_kv", "resume_gen"]
        )
        expected_kwargs = {"global_steps": 6}
        if preserve:
            expected_kwargs["preserve_kv_cache"] = True
        assert calls[0] == ("update", expected_kwargs)


def test_collect_pool_targets_requires_every_replica_to_support_preservation():
    eligible = _Replica(True)
    assert collect_rollout_pool_targets([eligible]).preserve_kv_cache is True
    assert collect_rollout_pool_targets([eligible, _Replica(False)]).preserve_kv_cache is False
    assert collect_rollout_pool_targets([]).preserve_kv_cache is False


@pytest.mark.asyncio
async def test_checkpoint_worker_forwards_the_preserve_flag():
    class Engine:
        wire_format = "named_tensors"

        def receive_weights(self, global_steps=None):
            self.global_steps = global_steps

            async def weights():
                yield "weight", object()

            return weights()

    class Adapter:
        async def update_weights(self, weights, **kwargs):
            self.kwargs = kwargs
            self.names = [name async for name, _tensor in weights]

    worker = object.__new__(CheckpointEngineWorker)
    worker.checkpoint_engine = Engine()
    worker.server_adapter = Adapter()
    await CheckpointEngineWorker.update_weights.__wrapped__(worker, global_steps=9, preserve_kv_cache=True)
    assert worker.server_adapter.kwargs == {
        "global_steps": 9,
        "wire_format": "named_tensors",
        "preserve_kv_cache": True,
    }
    assert worker.server_adapter.names == ["weight"]
