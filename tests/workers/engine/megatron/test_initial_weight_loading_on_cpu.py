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
"""Where MegatronEngine takes its initial weights from, with real Megatron dist checkpoints on one CPU process."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("megatron.core")

from megatron.core import dist_checkpointing  # noqa: E402
from megatron.core import parallel_state as mpu  # noqa: E402
from megatron.core.dist_checkpointing.core import CheckpointingException  # noqa: E402
from megatron.core.transformer import TransformerConfig  # noqa: E402
from megatron.core.transformer.module import MegatronModule  # noqa: E402

from verl.workers.config import McoreEngineConfig  # noqa: E402
from verl.workers.engine.megatron.transformer_impl import MegatronEngine  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _single_process_megatron(tmp_path_factory):
    owns_pg = not dist.is_initialized()
    if owns_pg:
        store = dist.FileStore(str(tmp_path_factory.mktemp("dist") / "store"), 1)
        dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    owns_mpu = not mpu.model_parallel_is_initialized()
    if owns_mpu:
        mpu.initialize_model_parallel()
    yield
    if owns_mpu:
        mpu.destroy_model_parallel()
    if owns_pg:
        dist.destroy_process_group()


class _Model(MegatronModule):
    def __init__(self, fill, head_size=8):
        super().__init__(TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1))
        self.decoder = torch.nn.Linear(4, 4)
        self.output_layer = torch.nn.Linear(4, head_size, bias=False)
        for param in self.parameters():
            torch.nn.init.constant_(param, fill)


def _save(path, prefix):
    path.mkdir()
    # Megatron's writer uses the CUDA device unconditionally, which CPU-only torch rejects.
    with patch("torch.cuda.synchronize"), patch("torch.cuda.current_device", return_value="cpu"):
        dist_checkpointing.save(_Model(fill=1.0).sharded_state_dict(prefix=prefix), str(path))
    return str(path)


def _load(model, is_value_model=False, **megatron_config):
    engine = SimpleNamespace(
        engine_config=McoreEngineConfig(**megatron_config),
        model_config=SimpleNamespace(local_path="/hf/model"),
        is_value_model=is_value_model,
        bridge=MagicMock(),
    )
    MegatronEngine._load_initial_weights(engine, [model])
    return engine.bridge.load_hf_weights


@pytest.mark.parametrize("prefix", ["", "module."])
def test_dist_checkpoint_loads_with_configured_prefix(tmp_path, prefix):
    path = _save(tmp_path / "ckpt", prefix)
    model = _Model(fill=0.0)

    load_hf_weights = _load(
        model, use_dist_checkpointing=True, dist_checkpointing_path=path, dist_checkpointing_prefix=prefix
    )

    assert all(torch.all(param == 1.0) for param in model.parameters())
    load_hf_weights.assert_not_called()


def test_value_model_keeps_its_head_with_prefixed_checkpoint(tmp_path):
    path = _save(tmp_path / "ckpt", "module.")
    model = _Model(fill=0.0, head_size=1)

    _load(
        model,
        is_value_model=True,
        use_dist_checkpointing=True,
        dist_checkpointing_path=path,
        dist_checkpointing_prefix="module.",
    )

    assert torch.all(model.decoder.weight == 1.0) and torch.all(model.decoder.bias == 1.0)
    assert torch.all(model.output_layer.weight == 0.0)


@pytest.mark.parametrize("is_value_model, mismatched", [(False, []), (True, ["output_layer.weight"])])
@pytest.mark.parametrize("use_dist_checkpointing", [False, True])
def test_null_path_loads_hf_weights(use_dist_checkpointing, is_value_model, mismatched):
    model = _Model(fill=0.0)

    load_hf_weights = _load(model, is_value_model, use_dist_checkpointing=use_dist_checkpointing)

    load_hf_weights.assert_called_once_with([model], "/hf/model", allowed_mismatched_params=mismatched)


@pytest.mark.parametrize("path", ["", "missing"])
def test_bad_path_does_not_fall_back_to_hf_weights(tmp_path, path):
    """An unset shell variable gives an empty path; it must fail instead of training from other weights."""
    path = str(tmp_path / path) if path else path

    with pytest.raises(CheckpointingException, match="does not exist"):
        _load(_Model(fill=0.0), use_dist_checkpointing=True, dist_checkpointing_path=path)
