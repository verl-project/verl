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

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from transformers import Qwen2Config

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config.model import HFModelConfig
from verl.workers.config.rollout import RolloutConfig, RolloutRuntimeConfig, validate_vllm_head_dtype

ROLLOUT_PYTHON = "/opt/verl/.venv-rollout/bin/python"


@pytest.mark.parametrize("trainer_mode", ["sync", "colocate_async", "separate_async"])
def test_rollout_runtime_hydra_override(trainer_mode):
    config_dir = Path(__file__).parents[3] / "verl" / "trainer" / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                f"trainer.v1.trainer_mode={trainer_mode}",
                "actor_rollout_ref.rollout.name=vllm",
                f"actor_rollout_ref.rollout.runtime.py_executable={ROLLOUT_PYTHON}",
                "actor_rollout_ref.rollout.runtime.startup_timeout_s=25.5",
            ],
        )
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert isinstance(rollout.runtime, RolloutRuntimeConfig)
    assert rollout.runtime.py_executable == ROLLOUT_PYTHON
    assert rollout.runtime.startup_timeout_s == 25.5
    assert config.ray_kwargs.ray_init.runtime_env.py_executable is None


def test_unset_rollout_runtime_preserves_other_backends_and_disaggregation():
    assert RolloutConfig(name="trtllm").runtime.py_executable is None
    config = RolloutConfig(name="sglang", disaggregation={"enabled": True})
    assert config.runtime.py_executable is None
    assert config.runtime.startup_timeout_s == 600.0


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True, "600", None])
def test_rollout_runtime_requires_positive_finite_timeout(timeout):
    with pytest.raises(ValueError, match="startup_timeout_s"):
        RolloutRuntimeConfig(py_executable=ROLLOUT_PYTHON, startup_timeout_s=timeout)


@pytest.mark.parametrize("path", ["", "python", "./python", "/bin/python -s", "/bin/$PYTHON", "/bin/python\n"])
def test_rollout_runtime_requires_single_absolute_executable(path):
    with pytest.raises(ValueError, match="py_executable"):
        RolloutRuntimeConfig(py_executable=path)


def test_rollout_runtime_preserves_venv_path(tmp_path):
    target = tmp_path / "base-python"
    target.touch()
    executable = tmp_path / "venv-python"
    executable.symlink_to(target)
    assert RolloutRuntimeConfig(py_executable=str(executable)).py_executable == str(executable)


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"name": "sglang"}, "rollout.name=vllm"),
        ({"name": "other"}, "rollout.name=vllm"),
        ({"name": "vllm", "mode": "unknown"}, "rollout.mode=async"),
        ({"name": "vllm", "disaggregation": {"enabled": True}}, "PD disaggregation"),
    ],
)
def test_rollout_runtime_rejects_unsupported_launches(options, reason):
    with pytest.raises(ValueError, match=reason):
        RolloutConfig(**options, runtime={"py_executable": ROLLOUT_PYTHON})


def test_rollout_runtime_validates_unstructured_config():
    with pytest.raises(ValueError, match="absolute POSIX path"):
        RolloutConfig(name="vllm", runtime=OmegaConf.create({"py_executable": "python"}))


@pytest.mark.parametrize(
    "engine_kwargs",
    [
        {"distributed_executor_backend": "ray"},
        {"distributed-executor-backend": "uni"},
        {"data_parallel_backend": "ray"},
        {"weight_transfer_config": {"backend": "sharded_rdt"}},
        {"weight-transfer-config": {"backend": "sharded_rdt"}},
    ],
)
def test_rollout_runtime_rejects_non_mp_executors(engine_kwargs):
    options = {"name": "vllm", "engine_kwargs": {"vllm": engine_kwargs}}
    assert RolloutConfig(**options).runtime.py_executable is None
    with pytest.raises(ValueError, match="rollout.runtime.py_executable"):
        RolloutConfig(**options, runtime=RolloutRuntimeConfig(py_executable=ROLLOUT_PYTHON))


def test_rollout_runtime_rejects_implicit_ray_executor():
    with pytest.raises(ValueError, match="sharded_rdt"):
        RolloutConfig(
            name="vllm",
            runtime={"py_executable": ROLLOUT_PYTHON},
            checkpoint_engine={"backend": "vllm_sharded_rdt"},
        )


def test_vllm_head_dtype_uses_checkpoint_and_model_overrides(tmp_path):
    Qwen2Config(architectures=["Qwen2ForCausalLM"], head_dtype="float32").save_pretrained(tmp_path)
    rollout = SimpleNamespace(dtype=torch.bfloat16, head_dtype=torch.bfloat16)
    actor = HFModelConfig(path=str(tmp_path), load_tokenizer=False)
    with pytest.raises(RuntimeError, match="head_dtype"):
        validate_vllm_head_dtype(actor.hf_config, rollout)

    for override in ({"head_dtype": "model"}, {"model_config": {"head_dtype": "bfloat16"}}):
        actor = HFModelConfig(path=str(tmp_path), load_tokenizer=False, override_config=override)
        validate_vllm_head_dtype(actor.hf_config, rollout)

    # Other training backends may configure projection precision outside the HF config.
    validate_vllm_head_dtype(SimpleNamespace(), SimpleNamespace(dtype=torch.bfloat16, head_dtype=torch.float32))


def test_max_num_batched_tokens_raised_when_chunked_prefill_disabled():
    # vLLMHttpServer._validate_configs raises max_num_batched_tokens to max_model_len
    # when chunked prefill is off; that write must not hit the frozen-field guard.
    config = RolloutConfig(name="vllm", enable_chunked_prefill=False, max_num_batched_tokens=8192)
    config.max_model_len = 32768
    config.max_num_batched_tokens = config.max_model_len
    assert config.max_num_batched_tokens == 32768


def test_prompt_length_must_be_positive():
    with pytest.raises(ValueError, match="prompt_length must be positive"):
        RolloutConfig(prompt_length=0)
    with pytest.raises(ValueError, match="prompt_length must be positive"):
        RolloutConfig(prompt_length=-1)
    # default and a sane value remain valid
    assert RolloutConfig().prompt_length == 512
    assert RolloutConfig(prompt_length=1).prompt_length == 1
