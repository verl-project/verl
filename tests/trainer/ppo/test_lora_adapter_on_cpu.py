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

import json
from unittest.mock import patch

import pytest
from hydra import compose, initialize_config_module

from verl.trainer.utils.config import validate_config
from verl.utils.tensor.model import get_lora_rank_from_adapter


@pytest.fixture
def adapter_config(tmp_path):
    # The GRPO from-adapter recipe supplies only the adapter directory.
    (tmp_path / "adapter_config.json").write_text('{"r": 8}')
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        return compose(
            config_name="ppo_trainer",
            overrides=[
                "algorithm.adv_estimator=grpo",
                "actor_rollout_ref.actor.use_kl_loss=true",
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.n=5",
                f"actor_rollout_ref.model.lora_adapter_path={tmp_path}",
            ],
        )


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_grpo_from_adapter_resolves_rank_before_dispatch(adapter_config, strategy):
    adapter_config.actor_rollout_ref.actor.strategy = strategy
    validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert adapter_config.actor_rollout_ref.model.lora_rank == 8


def test_explicit_lora_rank_is_preserved(adapter_config):
    adapter_config.actor_rollout_ref.model.lora_rank = 16
    validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert adapter_config.actor_rollout_ref.model.lora_rank == 16


def test_matching_nested_rank_sets_fsdp_rank(adapter_config):
    model = adapter_config.actor_rollout_ref.model
    model.lora.rank = 8
    validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert model.lora_rank == model.lora.rank == 8


@pytest.mark.parametrize("pattern, nested, expected", [({}, 16, 8), ({"q_proj": 16}, 8, 16)])
def test_conflicting_nested_rank_is_rejected(adapter_config, tmp_path, pattern, nested, expected):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 8, "rank_pattern": pattern}))
    model = adapter_config.actor_rollout_ref.model
    model.lora.rank = nested
    with pytest.raises(ValueError, match=rf"lora\.rank={nested}.*maximum rank {expected}"):
        validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert model.lora_rank == 0


@pytest.mark.parametrize("rank", [0, -1, True, 8.5, None, "8"])
def test_invalid_adapter_rank_is_rejected(adapter_config, tmp_path, rank):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": rank}))
    with pytest.raises(ValueError, match=rf"adapter_config\.json.*positive.*r={rank!r}"):
        validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert adapter_config.actor_rollout_ref.model.lora_rank == 0


@pytest.mark.parametrize("config", [None, [], {}, {"r": 8, "rank_pattern": []}, {"r": 8, "rank_pattern": None}])
def test_invalid_adapter_config_is_rejected(tmp_path, config):
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"adapter_config\.json"):
        get_lora_rank_from_adapter(tmp_path)


@pytest.mark.parametrize("rank", [0, -1, True, 8.5, None, "8"])
def test_invalid_rank_pattern_is_rejected(tmp_path, rank):
    config = {"r": 8, "rank_pattern": {"q_proj": 16, "v_proj": rank}}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="rank_pattern.*v_proj"):
        get_lora_rank_from_adapter(tmp_path)


@pytest.mark.parametrize("pattern, expected", [({}, 8), ({"q_proj": 4}, 8), ({"q_proj": 16, "v_proj": 4}, 16)])
def test_infers_maximum_adapter_rank(adapter_config, tmp_path, pattern, expected):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 8, "rank_pattern": pattern}))
    validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert adapter_config.actor_rollout_ref.model.lora_rank == expected


@pytest.mark.parametrize("top, nested", [(-1, 0), (0, -1)])
def test_negative_configured_rank_is_rejected(adapter_config, top, nested):
    model = adapter_config.actor_rollout_ref.model
    model.lora_rank, model.lora.rank = top, nested
    with pytest.raises(ValueError, match="non-negative"):
        validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert model.lora_rank == top


def test_empty_adapter_path_is_rejected(adapter_config):
    with pytest.raises(ValueError, match="adapter path"):
        get_lora_rank_from_adapter("")
    adapter_config.actor_rollout_ref.model.lora_adapter_path = ""
    with pytest.raises(ValueError, match="lora_adapter_path"):
        validate_config(adapter_config, use_reference_policy=True, use_critic=False)


@pytest.mark.parametrize("adapter_path, use_shm", [("hdfs://cluster/adapter", False), ("org/adapter", True)])
def test_infers_rank_from_local_copy(adapter_config, tmp_path, adapter_path, use_shm):
    model = adapter_config.actor_rollout_ref.model
    model.lora_adapter_path = adapter_path
    if use_shm:
        model.use_shm = True
    with patch("verl.utils.misc.fs.copy_to_local", return_value=str(tmp_path)) as copy_to_local:
        validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    copy_to_local.assert_called_once_with(adapter_path, use_shm=use_shm)
    assert model.lora_rank == 8
    assert model.lora_adapter_path == adapter_path


def test_sharded_p2p_rejects_inferred_lora_rank(adapter_config):
    adapter_config.actor_rollout_ref.rollout.checkpoint_engine.backend = "sharded_p2p"
    with pytest.raises(NotImplementedError, match="LoRA"):
        validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert adapter_config.actor_rollout_ref.model.lora_rank == 0


def test_vllm_rank_limit_only_applies_to_unmerged_adapters(adapter_config, tmp_path):
    (tmp_path / "adapter_config.json").write_text('{"r": 8, "rank_pattern": {"q_proj": 1024}}')
    model = adapter_config.actor_rollout_ref.model
    with pytest.raises(ValueError, match="lora_rank.*1024"):
        validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert model.lora_rank == 0

    model.lora.merge = True
    validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    assert model.lora_rank == 1024


def test_fsdp_loads_trainable_adapter_with_process_group(adapter_config, tmp_path, monkeypatch):
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from verl.utils.misc.config import omega_conf_to_dataclass
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.engine.fsdp.utils import fsdp_utils

    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    adapter = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        rank_pattern={"q_proj": 16},
        target_modules=["q_proj", "v_proj"],
        init_lora_weights=False,
    )
    source = get_peft_model(Qwen3ForCausalLM(config), adapter)
    source.save_pretrained(tmp_path, save_embedding_layers=False)

    validate_config(adapter_config, use_reference_policy=True, use_critic=False)
    model = adapter_config.actor_rollout_ref.model
    assert model.lora_rank == 16
    actor = omega_conf_to_dataclass(adapter_config.actor_rollout_ref.actor)
    monkeypatch.setattr(fsdp_utils, "get_device_name", lambda: "cpu")
    dist.init_process_group("gloo", init_method=(tmp_path / "rdzv").as_uri(), rank=0, world_size=1)
    try:
        engine = FSDPEngineWithLMHead(model, actor.engine, actor.optim, actor.checkpoint)
        assert engine._is_lora
        loaded = engine._build_lora_module(Qwen3ForCausalLM(config))
        torch.testing.assert_close(
            get_peft_model_state_dict(loaded, save_embedding_layers=False),
            get_peft_model_state_dict(source, save_embedding_layers=False),
        )
        assert all(p.requires_grad == ("lora_" in name) for name, p in loaded.named_parameters())
    finally:
        dist.destroy_process_group()
