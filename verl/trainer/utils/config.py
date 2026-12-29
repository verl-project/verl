# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""PPO trainer configuration validation helpers."""

from typing import Any, Literal, get_args

from omegaconf import DictConfig, OmegaConf

from verl.utils.misc.config import omega_conf_to_dataclass

__all__ = ["validate_config"]


def _validate_vllm_lora_rank(lora_rank: int) -> None:
    assert lora_rank > 0, f"lora_rank must be greater than 0, get {lora_rank}"
    try:
        from vllm.config.lora import MaxLoRARanks
    except Exception:
        MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]

    max_allowed = sorted(get_args(MaxLoRARanks))[-1]
    if lora_rank > max_allowed:
        raise ValueError(f"lora_rank must be less than or equal to {max_allowed}, but got {lora_rank}")


def _validate_router_replay_config(actor_config: Any, rollout_correction: Any) -> None:
    engine_config = getattr(actor_config, "engine", None)
    router_replay = getattr(engine_config, "router_replay", None)
    if (
        getattr(router_replay, "mode", "disabled") == "R2"
        and rollout_correction
        and rollout_correction.get("bypass_mode", False)
    ):
        raise ValueError(
            "router_replay.mode='R2' requires algorithm.rollout_correction.bypass_mode=False: "
            "R2 records routes while recomputing actor old_log_probs, but bypass mode skips that forward."
        )


def _validate_score_centering_config(config: DictConfig) -> None:
    algorithm_rc = config.algorithm.get("rollout_correction") or {}
    actor_rc = config.actor_rollout_ref.actor.policy_loss.get("rollout_correction") or {}
    if not (algorithm_rc.get("score_centering", False) or actor_rc.get("score_centering", False)):
        return
    if not (algorithm_rc.get("score_centering", False) and actor_rc.get("score_centering", False)):
        raise ValueError(
            "score centering must be enabled on both algorithm.rollout_correction and "
            "actor_rollout_ref.actor.policy_loss.rollout_correction."
        )
    from verl.trainer.config.algorithm import RolloutCorrectionConfig

    # both sides are plain mappings here, so run the dataclass checks on each
    RolloutCorrectionConfig(**algorithm_rc)
    RolloutCorrectionConfig(**actor_rc)
    if config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla") != "bypass_mode":
        raise ValueError("score centering requires actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode.")
    for key in ("bypass_mode", "loss_type", "rollout_is", "rollout_is_threshold"):
        if actor_rc.get(key) != algorithm_rc.get(key):
            raise ValueError(
                f"score centering requires actor_rollout_ref.actor.policy_loss.rollout_correction.{key} to match "
                f"algorithm.rollout_correction.{key}."
            )
    if config.actor_rollout_ref.actor.get("strategy") not in ("fsdp", "fsdp2", "veomni", "megatron"):
        raise ValueError("score centering requires actor_rollout_ref.actor.strategy=fsdp, fsdp2, veomni or megatron.")
    rollout = config.actor_rollout_ref.rollout
    if rollout.get("name") not in ("vllm", "sglang"):
        raise ValueError("score centering requires actor_rollout_ref.rollout.name to be vllm or sglang.")
    if rollout.get("topk_log_probs", 0) <= 0:
        raise ValueError("score centering requires actor_rollout_ref.rollout.topk_log_probs > 0.")
    if rollout.get("temperature", 1.0) <= 0:
        raise ValueError("score centering requires stochastic training rollouts with temperature > 0.")
    if rollout.get("name") == "sglang":
        from verl.workers.config.rollout import (
            validate_sglang_sampling_mask_config,
            validate_sglang_score_centering_sampling,
        )

        top_k = rollout.get("top_k", -1)
        validate_sglang_score_centering_sampling(
            top_k,
            rollout.get("top_p", 1.0),
            temperature=rollout.get("temperature", 1.0),
        )
        if top_k > 0:
            validate_sglang_sampling_mask_config(
                mtp=rollout.get("mtp"),
                engine_kwargs=rollout.get("engine_kwargs") or {},
                disaggregation=rollout.get("disaggregation"),
            )
    if (config.get("distillation") or {}).get("enabled", False):
        raise ValueError("score centering cannot be combined with distillation.")


def _validate_triage_config(config: DictConfig) -> None:
    if config.actor_rollout_ref.actor.policy_loss.get("loss_mode", "vanilla") != "triage":
        return
    if not config.actor_rollout_ref.rollout.get("calculate_log_probs", False):
        raise ValueError("policy_loss.loss_mode='triage' requires actor_rollout_ref.rollout.calculate_log_probs=True.")
    rc = config.algorithm.get("rollout_correction") or {}
    if not rc.get("bypass_mode", False):
        return
    # In bypass mode the trainer supplies rollout log-probs as old_log_probs and skips rejection sampling.
    actor_rc = config.actor_rollout_ref.actor.policy_loss.get("rollout_correction") or {}
    for correction in (rc, actor_rc):
        if correction.get("loss_type", "ppo_clip") != "ppo_clip":
            raise ValueError("TRIAGE in bypass mode requires loss_type=ppo_clip.")
        if correction.get("rollout_rs") is not None:
            raise ValueError("TRIAGE in bypass mode requires rollout_rs=null.")


def _validate_npo_config(config: DictConfig) -> None:
    actor = config.actor_rollout_ref.actor
    if (actor.get("policy_loss") or {}).get("loss_mode", "vanilla") != "npo":
        return
    rollout = config.actor_rollout_ref.rollout
    model = config.actor_rollout_ref.get("model") or {}
    v1 = config.trainer.get("v1") or {}
    trainer_mode = v1.get("trainer_mode", "sync")
    sync_step = (v1.get(trainer_mode) or {}).get("parameter_sync_step", 1) if trainer_mode == "separate_async" else 1
    fsdp_cfg = actor.get("fsdp_config") or {}
    train_bsz = (config.get("data") or {}).get("train_batch_size")
    mini_bsz = actor.get("ppo_mini_batch_size")
    single_window = train_bsz is None or mini_bsz is None or train_bsz == mini_bsz * sync_step
    requirements = {
        "trainer.use_v1=True": config.trainer.get("use_v1", True),
        "trainer.v1.trainer_mode=sync or separate_async": trainer_mode in ("sync", "separate_async"),
        "actor.strategy=fsdp2": actor.get("strategy") == "fsdp2",
        "fsdp_config.reshard_after_forward=True": fsdp_cfg.get("reshard_after_forward", True),
        "algorithm.rollout_correction.bypass_mode=True (the sampler's log-probabilities are the old ones)": (
            config.algorithm.get("rollout_correction") or {}
        ).get("bypass_mode", False),
        "rollout.name=vllm or sglang": rollout.get("name") in ("vllm", "sglang"),
        "rollout.calculate_log_probs=True": rollout.get("calculate_log_probs", False),
        "rollout.topk_log_probs > 0": rollout.get("topk_log_probs", 0) > 0,
        "model.use_fused_kernels=False (the loss needs the logits)": not model.get("use_fused_kernels", False),
        "actor.loss_agg_mode=token-mean": actor.get("loss_agg_mode") == "token-mean",
        "actor.use_kl_loss=False and algorithm.use_kl_in_reward=False": not actor.get("use_kl_loss", False)
        and not config.algorithm.get("use_kl_in_reward", False),
        "actor.entropy_coeff=0 and actor.calculate_entropy=False": actor.get("entropy_coeff", 0) == 0
        and not actor.get("calculate_entropy", False),
        "actor.ppo_epochs=1 (the anchor is evaluated once per batch)": actor.get("ppo_epochs", 1) == 1,
        "one optimizer mini-batch per step (data.train_batch_size == ppo_mini_batch_size * parameter_sync_step)": (
            single_window
        ),
        "fsdp_config.pad_to_length=False": not fsdp_cfg.get("pad_to_length", False),
        "full fine-tuning (no LoRA)": (model.get("lora") or {}).get("rank", 0) <= 0
        and model.get("lora_rank", 0) <= 0
        and model.get("lora_adapter_path") is None,
        "no distillation": not (config.get("distillation") or {}).get("enabled", False),
    }
    failed = [name for name, satisfied in requirements.items() if not satisfied]
    if failed:
        raise ValueError("policy_loss.loss_mode='npo' requires: " + "; ".join(failed))


def validate_config(
    config: DictConfig,
    use_reference_policy: bool,
    use_critic: bool,
) -> None:
    """Validate an OmegaConf DictConfig.

    Args:
        config (DictConfig): The OmegaConf DictConfig to validate.
        use_reference_policy (bool): is ref policy needed
        use_critic (bool): is critic needed
    """
    from verl.trainer.ppo.utils import validate_minibatching_config

    validate_minibatching_config(config)
    n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

    # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
    # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
    def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        settings = {
            "actor_rollout_ref.ref": "log_prob_micro_batch_size",
            "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
        }

        if name in settings:
            param = settings[name]
            param_per_gpu = f"{param}_per_gpu"

            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(
                    f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                    f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                )

    trainer_mode = OmegaConf.select(config, "trainer.v1.trainer_mode")
    pool_enabled = bool(OmegaConf.select(config, "actor_rollout_ref.rollout.kv_cache_pool.enabled", default=False))
    if trainer_mode == "separate_async" and pool_enabled:
        raise ValueError(
            "trainer.v1.trainer_mode='separate_async' does not support "
            "actor_rollout_ref.rollout.kv_cache_pool.enabled=True yet. "
            "Leave kv_cache_pool disabled, or use trainer_mode 'sync' or 'colocate_async'."
        )

    # Actor validation done in ActorConfig.__post_init__ and validate()
    actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    actor_config.validate(n_gpus, config.data.train_batch_size, config.actor_rollout_ref.model)
    _validate_router_replay_config(actor_config, config.algorithm.get("rollout_correction", None))
    _validate_score_centering_config(config)
    _validate_triage_config(config)
    _validate_npo_config(config)

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        is_npo = (config.actor_rollout_ref.actor.get("policy_loss") or {}).get("loss_mode") == "npo"
        if use_reference_policy and not is_npo:
            # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.ref",
            )

        # The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
        check_mutually_exclusive(
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
            "actor_rollout_ref.rollout",
        )

    if config.algorithm.get("use_kl_in_reward", False) and config.actor_rollout_ref.actor.use_kl_loss:
        print("NOTICE: You have both enabled in-reward kl and kl loss.")

    # critic
    if use_critic:
        critic_config = omega_conf_to_dataclass(config.critic)
        critic_config.validate(n_gpus, config.data.train_batch_size)

    if config.data.get("val_batch_size", None) is not None:
        print(
            "WARNING: val_batch_size is deprecated."
            + " Validation datasets are sent to inference engines as a whole batch,"
            + " which will schedule the memory themselves."
        )

    # check eval config
    if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
        assert config.actor_rollout_ref.rollout.temperature > 0, (
            "validation gen temperature should be greater than 0 when enabling do_sample"
        )

    # check LoRA rank in vLLM
    lora_config = config.actor_rollout_ref.model.get("lora", {})
    lora_rank = lora_config.get("rank", 0)
    if lora_rank <= 0:
        lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
    ce_backend = config.actor_rollout_ref.rollout.get("checkpoint_engine", {}).get("backend")
    if lora_rank > 0 and ce_backend == "sharded_p2p":
        raise NotImplementedError(
            f"checkpoint_engine.backend={ce_backend!r} does not support LoRA: its shard export bypasses the "
            "trainer-side LoRA merge and adapter export"
        )
    if lora_config.get("merge", False):
        lora_rank = 0
    if lora_rank > 0 and config.actor_rollout_ref.rollout.name == "vllm":
        _validate_vllm_lora_rank(lora_rank)

    print("[validate_config] All configuration checks passed successfully!")
