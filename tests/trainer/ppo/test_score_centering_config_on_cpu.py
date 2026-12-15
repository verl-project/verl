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

"""Validate the score-centering example's sparse actor mirror against real Hydra defaults."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from verl.trainer.utils.config import _validate_score_centering_config, validate_config
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config.model import MtpConfig
from verl.workers.config.rollout import RolloutConfig, validate_sglang_score_centering_sampling


def _compose_score_centering_config(rollout_overrides):
    config_dir = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config"
    # The example deliberately passes only the existing correction fields to the actor mirror.
    # New algorithm YAML defaults must not require another manually synchronized mode field.
    overrides = [
        "algorithm.rollout_correction.bypass_mode=true",
        "algorithm.rollout_correction.loss_type=reinforce",
        "algorithm.rollout_correction.rollout_is=token",
        "algorithm.rollout_correction.rollout_is_threshold=2.0",
        "algorithm.rollout_correction.score_centering=true",
        "actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode",
        "+actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=true",
        "+actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=reinforce",
        "+actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=token",
        "+actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=2.0",
        "+actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=true",
        "actor_rollout_ref.rollout.topk_log_probs=128",
        "actor_rollout_ref.rollout.calculate_log_probs=true",
        *rollout_overrides,
    ]
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="ppo_trainer", overrides=overrides)


@pytest.mark.parametrize(
    "name, top_p, top_k",
    [
        ("vllm", 1.0, -1),
        ("vllm", 0.9, -1),
        ("vllm", 0.9, 64),
        ("vllm", 1.0, 256),
        ("sglang", 1.0, -1),
        ("sglang", 0.9, 64),
        ("sglang", 1.0, 256),
    ],
)
def test_example_mirror_accepts_real_hydra_defaults_without_a_manual_centering_mode(name, top_p, top_k):
    config = _compose_score_centering_config(
        [
            f"actor_rollout_ref.rollout.name={name}",
            f"actor_rollout_ref.rollout.top_p={top_p}",
            f"actor_rollout_ref.rollout.top_k={top_k}",
        ]
    )
    _validate_score_centering_config(config)
    rollout_cfg = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert isinstance(rollout_cfg, RolloutConfig)
    assert rollout_cfg.name == name
    assert rollout_cfg.top_p == top_p
    assert rollout_cfg.top_k == top_k


@pytest.mark.parametrize("top_k", [-1, 0])
@pytest.mark.parametrize("truncation", ["top_p=0.9", "min_p=0.05"])
def test_sglang_score_centering_rejects_unbounded_truncation(top_k, truncation):
    config = _compose_score_centering_config(
        [
            "actor_rollout_ref.rollout.name=sglang",
            f"actor_rollout_ref.rollout.top_k={top_k}",
            f"actor_rollout_ref.rollout.{truncation}",
        ]
    )
    with pytest.raises(ValueError, match="SGLang score centering requires sampling top_k > 0"):
        _validate_score_centering_config(config)


@pytest.mark.parametrize("top_k", [-1, 0])
def test_sglang_score_centering_sampling_validator_rejects_unbounded_min_p(top_k):
    with pytest.raises(ValueError, match="SGLang score centering requires sampling top_k > 0"):
        validate_sglang_score_centering_sampling(top_k, 1.0, 0.05)


@pytest.mark.parametrize(
    "rollout_overrides, correction, error",
    [
        pytest.param({}, {"bypass_mode": True}, "topk_log_probs", id="plain-logprobs"),
        pytest.param({"topk_log_probs": 64, "top_k": 64}, {"bypass_mode": True}, None, id="sampling-mask"),
        pytest.param({"topk_log_probs": 64}, {"rollout_is": "token"}, "top_k", id="unbounded-mask"),
        pytest.param({}, {"rollout_is": "token"}, "topk_log_probs", id="token-is"),
        pytest.param({}, {"rollout_is": "sequence"}, "topk_log_probs", id="sequence-is"),
        pytest.param({}, {"rollout_is": "token", "rollout_is_threshold": None}, None, id="disabled-is"),
        pytest.param({}, {"rollout_rs": "token_k1", "rollout_rs_threshold": 1.1}, "topk_log_probs", id="rs"),
        pytest.param({}, {}, None, id="decoupled-mode"),
        pytest.param({"min_p": 0.0, "top_p": 0.9}, {"bypass_mode": True}, None, id="top-p-only"),
        pytest.param({"min_p": 0.0, "top_k": 64}, {"bypass_mode": True}, None, id="top-k-only"),
        pytest.param({"min_p": 0.0, "val_kwargs": {"min_p": 0.05}}, {"bypass_mode": True}, None, id="validation-only"),
        pytest.param(
            {"topk_log_probs": 64, "top_k": 64, "agent": {"default_agent_loop": "tool_agent"}},
            {"bypass_mode": True},
            "single-turn",
            id="tool-agent",
        ),
        pytest.param(
            {"topk_log_probs": 64, "top_k": 64, "multi_turn": {"enable": True}},
            {"rollout_is": "token"},
            "single-turn",
            id="multi-turn",
        ),
        pytest.param({"name": "vllm"}, {"bypass_mode": True}, None, id="vllm"),
        pytest.param({"name": "vllm", "logprobs_mode": "raw_logprobs"}, {}, None, id="vllm-no-correction"),
        pytest.param(
            {"name": "vllm", "min_p": 0.0, "presence_penalty": -0.5, "logprobs_mode": "raw_logprobs"},
            {"bypass_mode": True},
            "processed_logprobs",
            id="vllm-penalty",
        ),
        pytest.param(
            {"name": "vllm", "engine_kwargs": {"vllm": {"logprobs_mode": "raw_logprobs"}}},
            {"rollout_is": "token"},
            "processed_logprobs",
            id="vllm-override",
        ),
        pytest.param(
            {
                "name": "vllm",
                "disaggregation": {"enabled": True, "decode_engine_kwargs": {"logprobs-mode": "raw_logprobs"}},
            },
            {"bypass_mode": True},
            "processed_logprobs",
            id="vllm-decode",
        ),
    ],
)
def test_ppo_config_checks_rollout_logprobs(rollout_overrides, correction, error):
    config_dir = Path(__file__).resolve().parents[3] / "verl" / "trainer" / "config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                "actor_rollout_ref.actor.use_dynamic_bsz=true",
                "actor_rollout_ref.rollout.name=sglang",
                "actor_rollout_ref.rollout.min_p=0.05",
            ],
        )
    config.algorithm.rollout_correction.merge_with(correction)
    with open_dict(config.actor_rollout_ref.rollout):
        config.actor_rollout_ref.rollout.merge_with(rollout_overrides)

    if error:
        with pytest.raises(ValueError, match=error):
            validate_config(config, use_reference_policy=False, use_critic=False)
    else:
        validate_config(config, use_reference_policy=False, use_critic=False)


@pytest.fixture(params=["hydra", "rollout_config"])
def validate_sglang_config(request):
    def validate(*overrides, top_k=64):
        config = _compose_score_centering_config(
            [
                "actor_rollout_ref.rollout.name=sglang",
                f"actor_rollout_ref.rollout.top_k={top_k}",
                *overrides,
            ]
        )
        if request.param == "hydra":
            _validate_score_centering_config(config)
        else:
            rollout = config.actor_rollout_ref.rollout
            RolloutConfig(
                name=rollout.name,
                calculate_log_probs=rollout.calculate_log_probs,
                logprobs_mode=rollout.logprobs_mode,
                topk_log_probs=rollout.topk_log_probs,
                top_k=rollout.top_k,
                mtp=rollout.mtp,
                engine_kwargs=rollout.engine_kwargs,
                disaggregation=rollout.disaggregation,
            )

    return validate


@pytest.mark.parametrize(
    "enable_rollout, mtp_algorithm, engine_algorithm, rejected",
    [
        ("true", None, "DFLASH", True),
        ("true", "dflash", "EAGLE", False),
        ("true", "DsPaRk", "EAGLE", False),
        ("false", None, "NONE", False),
        ("false", "DFLASH", "EAGLE", True),
    ],
)
def test_sglang_sampling_mask_uses_effective_mtp_algorithm(
    validate_sglang_config, enable_rollout, mtp_algorithm, engine_algorithm, rejected
):
    overrides = [
        "actor_rollout_ref.model.mtp.enable=true",
        f"actor_rollout_ref.model.mtp.enable_rollout={enable_rollout}",
        f"+actor_rollout_ref.rollout.engine_kwargs.sglang.speculative_algorithm={engine_algorithm}",
    ]
    if mtp_algorithm is not None:
        overrides.append(f"actor_rollout_ref.model.mtp.speculative_algorithm={mtp_algorithm}")

    if rejected:
        with pytest.raises(ValueError, match="return_sampling_mask.*DFlash/DSPARK"):
            validate_sglang_config(*overrides)
    else:
        validate_sglang_config(*overrides)


@pytest.mark.parametrize("mtp", [MtpConfig(enable=True, enable_rollout=True), {"enable": True, "enable_rollout": True}])
def test_sglang_sampling_mask_rejects_default_mtp_algorithm_in_direct_config(mtp):
    with pytest.raises(ValueError, match="return_sampling_mask.*DFlash/DSPARK.*EAGLE"):
        RolloutConfig(
            name="sglang",
            calculate_log_probs=True,
            logprobs_mode="processed_logprobs",
            topk_log_probs=128,
            top_k=64,
            mtp=mtp,
        )


@pytest.mark.parametrize("algorithm", ["EAGLE", "false", "DFLASH", "DSPARK", "NONE", "null", "''"])
def test_sglang_sampling_mask_checks_engine_algorithm(validate_sglang_config, algorithm):
    overrides = (
        "actor_rollout_ref.rollout.mtp=null",
        f"+actor_rollout_ref.rollout.engine_kwargs.sglang.speculative_algorithm={algorithm}",
    )
    if algorithm in ("EAGLE", "false"):
        with pytest.raises(ValueError, match="return_sampling_mask.*DFlash/DSPARK"):
            validate_sglang_config(*overrides)
    else:
        validate_sglang_config(*overrides)


@pytest.mark.parametrize("value", [None, "0", " 1 ", "1", "true", "YES", "y"])
def test_sglang_sampling_mask_warns_for_missing_driver_pd_opt_in(validate_sglang_config, monkeypatch, recwarn, value):
    env_var = "SGLANG_ENABLE_DISAGG_SAMPLING_MASK"
    if value is None:
        monkeypatch.delenv(env_var, raising=False)
    else:
        monkeypatch.setenv(env_var, value)

    override = "actor_rollout_ref.rollout.disaggregation.enabled=true"
    if value in (None, "0", " 1 "):
        with pytest.warns(UserWarning, match=f"{env_var}=1 on both prefill and decode servers.*multi-node Ray"):
            validate_sglang_config(override)
    else:
        validate_sglang_config(override)
        assert not recwarn


def test_sglang_mask_pd_with_missing_driver_opt_in_still_rejects_eagle(validate_sglang_config, monkeypatch):
    monkeypatch.delenv("SGLANG_ENABLE_DISAGG_SAMPLING_MASK", raising=False)
    with pytest.raises(ValueError, match="return_sampling_mask.*DFlash/DSPARK.*EAGLE"):
        validate_sglang_config(
            "actor_rollout_ref.rollout.disaggregation.enabled=true",
            "actor_rollout_ref.rollout.mtp=null",
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.speculative_algorithm=EAGLE",
        )


@pytest.mark.parametrize(
    "top_k, configured_max_tokens, expected_max_tokens",
    [
        (64, None, None),
        (4096, None, 4352),
        (5000, None, 5256),
        (5000, 5000, 5256),
        (5000, 6000, 6000),
    ],
)
def test_sglang_sampling_mask_capacity_reserves_tie_headroom(top_k, configured_max_tokens, expected_max_tokens):
    overrides = [
        "actor_rollout_ref.rollout.name=sglang",
        f"actor_rollout_ref.rollout.top_k={top_k}",
        f"actor_rollout_ref.rollout.topk_log_probs={top_k}",
    ]
    if configured_max_tokens is not None:
        overrides.append(
            f"+actor_rollout_ref.rollout.engine_kwargs.sglang.sampling_mask_max_tokens={configured_max_tokens}"
        )
    config = _compose_score_centering_config(overrides)
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert rollout.engine_kwargs["sglang"].get("sampling_mask_max_tokens") == expected_max_tokens


@pytest.mark.parametrize("top_k", [-1, 0])
def test_sglang_untruncated_score_centering_allows_pd_and_mtp(validate_sglang_config, monkeypatch, top_k):
    monkeypatch.delenv("SGLANG_ENABLE_DISAGG_SAMPLING_MASK", raising=False)
    validate_sglang_config(
        "actor_rollout_ref.rollout.disaggregation.enabled=true",
        "actor_rollout_ref.model.mtp.enable=true",
        "actor_rollout_ref.model.mtp.enable_rollout=true",
        top_k=top_k,
    )
