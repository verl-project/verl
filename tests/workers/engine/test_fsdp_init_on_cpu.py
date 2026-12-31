# Copyright 2026 Individual Contributor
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

from types import SimpleNamespace

import pytest
import torch

from verl.utils.tensor import model as model_utils
from verl.workers.engine.fsdp import transformer_impl


@pytest.mark.parametrize(
    "strategy,tied,rank,device",
    [
        ("fsdp2", False, 0, "cpu"),
        ("fsdp2", False, 1, "meta"),
        ("fsdp2", False, 2, "meta"),
        ("fsdp2", False, 3, "meta"),
        ("fsdp2", True, 1, "cpu"),
        ("fsdp", False, 2, "cpu"),
        ("fsdp", False, 3, "meta"),
        # Conservatively keep mesh-scoped init for fsdp_turbo until verified separately.
        ("fsdp_turbo", False, 2, "cpu"),
    ],
)
def test_hybrid_shard_weight_init(monkeypatch, strategy, tied, rank, device):
    # In a 2x2 mesh, ranks 0 and 2 both lead a shard group, but only rank 0 broadcasts for FSDP2.
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    loader = SimpleNamespace(from_pretrained=lambda **kwargs: torch.nn.Linear(2, 2))
    monkeypatch.setattr(model_utils, "get_hf_auto_model_class", lambda hf_config: loader)
    monkeypatch.setattr(transformer_impl, "apply_monkey_patch", lambda **kwargs: None)

    engine = object.__new__(transformer_impl.FSDPEngine)
    engine.device_mesh = SimpleNamespace(get_coordinate=lambda: divmod(rank, 2))
    engine.engine_config = transformer_impl.FSDPEngineConfig(strategy=strategy, fsdp_size=2)
    engine.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(tie_word_embeddings=tied),
        model_type="language_model",
        local_path="unused",
        trust_remote_code=False,
        use_liger=False,
        fused_kernel_options=None,
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
    )
    engine.use_remove_padding = True
    engine.ulysses_sequence_parallel_size = 1

    assert engine._build_module().weight.device.type == device
