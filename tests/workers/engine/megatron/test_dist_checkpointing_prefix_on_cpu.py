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
"""MegatronEngine loads initial weights from real Megatron dist checkpoints whose keys carry a prefix."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

pytest.importorskip("megatron.core")

from megatron.core import dist_checkpointing  # noqa: E402
from megatron.core import parallel_state as mpu  # noqa: E402
from megatron.core.transformer import TransformerConfig  # noqa: E402
from megatron.core.transformer.module import MegatronModule  # noqa: E402

from verl.workers.config import McoreEngineConfig, McoreOptimizerConfig  # noqa: E402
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


def _load(model, path, prefix, is_value_model=False):
    """Run the engine's model build with ``model`` standing in for the bridge-built one."""
    engine = object.__new__(MegatronEngine)
    engine.engine_config = McoreEngineConfig(
        use_dist_checkpointing=True, dist_checkpointing_path=path, dist_checkpointing_prefix=prefix
    )
    engine.optimizer_config = McoreOptimizerConfig()
    engine.model_config = OmegaConf.create({"hf_config": {}})
    engine.is_value_model = is_value_model
    engine.bridge = engine.provider = engine.peft_cls = None
    engine.enable_routing_replay = False
    with patch("verl.workers.engine.megatron.utils.megatron_utils.make_megatron_module", return_value=([model], None)):
        engine._build_megatron_module()


@pytest.mark.parametrize("prefix", ["", "module."])
def test_dist_checkpoint_loads_with_configured_prefix(tmp_path, prefix):
    path = _save(tmp_path / "ckpt", prefix)
    model = _Model(fill=0.0)

    _load(model, path, prefix)

    assert all(torch.all(param == 1.0) for param in model.parameters())


def test_value_model_keeps_its_head_with_prefixed_checkpoint(tmp_path):
    path = _save(tmp_path / "ckpt", "module.")
    model = _Model(fill=0.0, head_size=1)

    _load(model, path, "module.", is_value_model=True)

    assert torch.all(model.decoder.weight == 1.0) and torch.all(model.decoder.bias == 1.0)
    assert torch.all(model.output_layer.weight == 0.0)
