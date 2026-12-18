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
"""TorchTitan engine settings that EP, CP and replicate-only data parallelism depend on.

torchtitan's ``Trainer`` is patched, so only verl's side is under test. ``torchtitan.*`` is
stubbed when it is not installed, as ``test_veomni_optimizer_build_on_cpu.py`` does for VeOmni.
"""

import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from torch.distributed.fsdp import FSDPModule

_stubs = {}
if importlib.util.find_spec("torchtitan") is None:
    for _mod in (
        "torchtitan",
        "torchtitan.components",
        "torchtitan.components.checkpoint",
        "torchtitan.components.loss",
        "torchtitan.components.optimizer",
        "torchtitan.config",
        "torchtitan.distributed",
        "torchtitan.distributed.activation_checkpoint",
        "torchtitan.distributed.context_parallel",
        "torchtitan.distributed.parallel_dims",
        "torchtitan.models",
        "torchtitan.models.common",
        "torchtitan.models.common.attention",
        "torchtitan.models.qwen3",
        "torchtitan.trainer",
    ):
        _stubs[_mod] = MagicMock()
    # A real class: NoOpDataLoader and its Config subclass these.
    _base_dataloader = type("BaseDataLoader", (), {"Config": type("Config", (), {})})
    _stubs["torchtitan.components.dataloader"] = SimpleNamespace(BaseDataLoader=_base_dataloader)
sys.modules.update(_stubs)

from verl.workers.config import TorchtitanEngineConfig, TorchtitanOptimizerConfig  # noqa: E402
from verl.workers.engine.torchtitan import transformer_impl  # noqa: E402
from verl.workers.engine.torchtitan.transformer_impl import TorchTitanEngine  # noqa: E402

# Only the import above needs them; other tests in this process should see torchtitan as missing.
for _mod in _stubs:
    del sys.modules[_mod]


def _construct(**engine_kwargs):
    """Run ``TorchTitanEngine.__init__`` with torchtitan patched out; return the engine and the patches."""
    model_config = SimpleNamespace(hf_config=None, path="/models/qwen3", use_remove_padding=True)
    model_part = MagicMock()
    names = (
        "OptimizersContainer",
        "ParamGroupConfig",
        "LRSchedulersContainer",
        "ParallelismConfig",
        "CheckpointManager",
        "CompileConfig",
        "Trainer",
        "enable_fsdp_gradient_division",
    )
    with (
        patch.object(transformer_impl, "derive_torchtitan_name_and_flavor", return_value=("qwen3", "0.6B")),
        patch.object(transformer_impl, "importlib"),
        patch.object(TorchTitanEngine, "_init_device_mesh"),
        patch.multiple(transformer_impl, TrainingConfig=MagicMock(return_value=SimpleNamespace(seq_len=2048))),
        patch.multiple(transformer_impl, **{name: MagicMock() for name in names}),
    ):
        transformer_impl.Trainer.return_value.model_parts = [model_part]
        engine = TorchTitanEngine(
            model_config,
            TorchtitanEngineConfig(**engine_kwargs),
            TorchtitanOptimizerConfig(lr=1e-5),
            checkpoint_config=None,
        )
        return engine, SimpleNamespace(
            training=transformer_impl.TrainingConfig.call_args.kwargs,
            grad_division=transformer_impl.enable_fsdp_gradient_division,
            model_part=model_part,
        )


@pytest.mark.parametrize("offload_policy", [False, True])
def test_cuda_graphs_are_disabled(offload_policy):
    # torchtitan rejects EP > 1 with its default token dispatcher while CUDA graphs are on.
    _, built = _construct(offload_policy=offload_policy, expert_parallel_size=2, data_parallel_shard_size=2)
    assert built.training["disable_cuda_graphs"] is True


@pytest.mark.parametrize(
    "shard, replicate, divide_by",
    [
        (2, 1, 2),
        (1, 2, 2),  # replicate-only is HSDP over a size-1 shard axis: still FSDP modules
        (2, 2, 4),
    ],
)
def test_gradients_are_averaged_over_every_data_parallel_rank(shard, replicate, divide_by):
    _, built = _construct(data_parallel_shard_size=shard, data_parallel_replicate_size=replicate)
    built.grad_division.assert_called_once_with(built.model_part, divide_by)


def test_single_data_parallel_rank_keeps_torchtitan_default():
    _, built = _construct()
    built.grad_division.assert_not_called()


@pytest.mark.parametrize("shard", [1, 2])
def test_eval_mode_reshards_the_fsdp_root(shard):
    # FSDP2 leaves the root unsharded after forward, and torchtitan wraps the model in every layout.
    engine = TorchTitanEngine.__new__(TorchTitanEngine)
    engine.engine_config = TorchtitanEngineConfig(data_parallel_shard_size=shard)
    root = MagicMock(spec=FSDPModule)
    engine.module = [root]
    with transformer_impl.EngineEvalModeCtx(engine, disable_auto_offload=True):
        pass
    root.reshard.assert_called_once_with()


def _pad_engine(cp, attn_type="flex", pad_to_length=False, bucket=1024):
    engine = TorchTitanEngine.__new__(TorchTitanEngine)
    engine.engine_config = TorchtitanEngineConfig(
        context_parallel_size=cp, attn_type=attn_type, pad_to_length=pad_to_length, pad_to_length_bucket=bucket
    )
    return engine


@pytest.mark.parametrize("attn_type", ["flex", "flex_flash"])
@pytest.mark.parametrize("cp", [2, 4])
def test_flex_context_parallel_pads_to_cp_blocks(cp, attn_type):
    # FlexAttention CP shards the BlockMask, which needs Q_LEN % (cp * 128) == 0.
    engine = _pad_engine(cp, attn_type)
    for packed in (1, 127, 128, 255, 3172, 4096, 12001):
        padded = packed + engine._get_packed_pad_size(packed)
        assert padded % (cp * 128) == 0
        assert padded - packed < cp * 128


def test_varlen_context_parallel_pads_to_load_balancer_chunks():
    engine = _pad_engine(cp=2, attn_type="varlen")
    assert engine._get_packed_pad_size(3171) == 1
    assert engine._get_packed_pad_size(3172) == 0


@pytest.mark.parametrize("bucket, multiple", [(1024, 1024), (640, 1280)])
def test_flex_context_parallel_with_buckets(bucket, multiple):
    engine = _pad_engine(cp=2, pad_to_length=True, bucket=bucket)
    for packed in (1, 700, 1024, 3172):
        assert (packed + engine._get_packed_pad_size(packed)) % multiple == 0


def test_no_context_parallel_no_padding():
    engine = _pad_engine(cp=1)
    assert engine._get_packed_pad_size(3172) == 0


@pytest.mark.parametrize(
    "engine_kwargs",
    [
        dict(context_parallel_size=32),  # pads to multiples of 32 * 128 = 4096
        dict(context_parallel_size=2, pad_to_length=True, pad_to_length_bucket=1000),  # lcm(1000, 256) = 32000
        dict(pad_to_length=True, pad_to_length_bucket=4096),
    ],
)
def test_padding_alignment_must_fit_the_rope_cache(engine_kwargs):
    # Pad positions index the RoPE cache, 2048 positions by default.
    with pytest.raises(ValueError, match="RoPE cache length"):
        _construct(**engine_kwargs)


@pytest.mark.parametrize(
    "engine_kwargs",
    [dict(context_parallel_size=16), dict(context_parallel_size=2, pad_to_length=True), dict(pad_to_length=True)],
)
def test_padding_alignment_within_the_rope_cache_is_accepted(engine_kwargs):
    _construct(**engine_kwargs)
