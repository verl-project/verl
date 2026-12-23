# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""Shared PPO batch computations."""

import inspect
from typing import Callable, Optional

import numpy as np
import torch

from verl import DataProto
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.utils.tensor.torch_functional import masked_mean


def _accepts_metadata_keyword(fn: Callable, name: str) -> bool:
    """Keep fixed estimator signatures compatible when forwarding batch metadata."""
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    parameter = parameters.get(name)
    if parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_spec_decode_metrics(
    spec_drafts,
    spec_accepts,
    spec_verifies,
    non_padding_mask=None,
) -> dict:
    """Aggregate per-request speculative decoding stats.

    Ratios are computed per request and then averaged, so long and short
    responses have equal metric weight.

    The three inputs come from the rollout engine (vLLM request spec-decode
    stats or sglang ``meta_info["spec_*"]`` keys). Either all three are ``None``
    (caller didn't fetch them, e.g. spec rollout disabled) and the function
    is a no-op, or all three are populated; mixed state is a programmer error.

    ``non_padding_mask`` is a numpy bool array used by sync PPO to drop padded
    placeholder samples; pass ``None`` for async PPO.
    """
    if spec_drafts is None and spec_accepts is None and spec_verifies is None:
        return {}
    assert spec_drafts is not None and spec_accepts is not None and spec_verifies is not None, (
        "spec_decode metrics require all three of spec_num_draft_tokens / "
        "spec_num_accepted_tokens / spec_num_verify_steps; got partial inputs"
    )

    drafts = spec_drafts.tolist() if hasattr(spec_drafts, "tolist") else list(spec_drafts)
    accepts = spec_accepts.tolist() if hasattr(spec_accepts, "tolist") else list(spec_accepts)
    verifies = spec_verifies.tolist() if hasattr(spec_verifies, "tolist") else list(spec_verifies)

    if non_padding_mask is not None:
        drafts = [d for d, keep in zip(drafts, non_padding_mask, strict=True) if keep]
        accepts = [a for a, keep in zip(accepts, non_padding_mask, strict=True) if keep]
        verifies = [v for v, keep in zip(verifies, non_padding_mask, strict=True) if keep]

    if len(drafts) == 0:
        return {}

    # Treat zero-denominator samples as 0.0 and keep them in the mean.
    per_sample_accept_rate = [(a / d) if d > 0 else 0.0 for a, d in zip(accepts, drafts, strict=True)]
    per_sample_accept_length = [(1.0 + a / v) if v > 0 else 0.0 for a, v in zip(accepts, verifies, strict=True)]

    n = len(drafts)
    return {
        "rollout/spec_accept_rate": float(sum(per_sample_accept_rate) / n),
        "rollout/spec_accept_length": float(sum(per_sample_accept_length) / n),
    }


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.POLYSEG_SCI or adv_estimator == "polyseg_sci":
        # PolySeg-Sci consumes a vector of corrected boundary values produced
        # by the science harness.  It deliberately has no scalar fallback:
        # omitting endpoint data must fail closed instead of silently training
        # the old terminal-feedback path.
        from verl.trainer.ppo.polyseg_sci import compute_polyseg_science_advantage_registered

        advantages, returns = compute_polyseg_science_advantage_registered(
            token_level_rewards=data.batch.get("token_level_rewards"),
            response_mask=data.batch["response_mask"],
            values=data.batch.get("values"),
            config=config,
            batch=data.batch,
            non_tensor_batch=data.non_tensor_batch,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator in (AdvantageEstimator.POLYSEG, AdvantageEstimator.POLYSEG_GAE, "polyseg", "polyseg_gae"):
        # Segment rewards, values and masks are carried as optional batch
        # fields.  The registered estimator maps one macro advantage to every
        # action token in its segment; it does not duplicate a macro reward in
        # the token reward tensor.
        advantages, returns = core_algos.get_adv_estimator_fn(adv_estimator)(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            values=data.batch.get("values"),
            config=config,
            batch=data.batch,
            non_tensor_batch=data.non_tensor_batch,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        # PolySeg keeps critic diagnostics in the non-tensor side channel so
        # padding-free workers never interpret them as token sequences.
        if adv_estimator in (AdvantageEstimator.POLYSEG, AdvantageEstimator.POLYSEG_GAE, "polyseg", "polyseg_gae"):
            for source_key, metric_key in (
                ("polyseg_critic_mse", "polyseg/critic_mse"),
                ("polyseg_bellman_residual_mse", "polyseg/bellman_residual_mse"),
                ("polyseg_bellman_closure_residual", "polyseg/bellman_closure_residual"),
                ("polyseg_confidence_bonus", "polyseg/confidence_bonus"),
                ("polyseg_confidence_radius", "polyseg/confidence_radius"),
                ("polyseg_confidence_delta", "polyseg/confidence_delta"),
                ("polyseg_confidence_pre_update", "polyseg/confidence_pre_update"),
                ("polyseg_feature_condition", "polyseg/feature_condition"),
                ("polyseg_feature_min_eigenvalue", "polyseg/feature_min_eigenvalue"),
                ("polyseg_feature_effective_samples", "polyseg/effective_samples"),
                ("polyseg_feature_batch_samples", "polyseg/batch_samples"),
                ("polyseg_estimator_sample_count", "polyseg/estimator_samples"),
                ("polyseg_transition_effective_samples", "polyseg/transition_samples"),
                ("polyseg_feature_dimension", "polyseg/feature_dimension"),
                ("polyseg_transition_confidence_bonus", "polyseg/transition_confidence_bonus"),
                ("polyseg_transition_feature_condition", "polyseg/transition_feature_condition"),
                ("polyseg_transition_feature_min_eigenvalue", "polyseg/transition_min_eigenvalue"),
                ("polyseg_kappa_segment", "polyseg/kappa_segment"),
                ("polyseg_kappa_segment_upper", "polyseg/kappa_segment_upper"),
                ("polyseg_kappa_segment_selected_upper", "polyseg/kappa_segment_selected_upper"),
                ("polyseg_kappa_trajectory", "polyseg/kappa_trajectory"),
                ("polyseg_kappa_trajectory_upper", "polyseg/kappa_trajectory_upper"),
                ("polyseg_nominal_observations", "polyseg/nominal_observations"),
                ("polyseg_dependence_cluster_count", "polyseg/dependence_cluster_count"),
                ("polyseg_total_observation_weight", "polyseg/total_observation_weight"),
                ("polyseg_weighted_ess_ratio", "polyseg/weighted_ess_ratio"),
                ("polyseg_dependence_weighted_by_duration", "polyseg/dependence_weighted_by_duration"),
                ("polyseg_effective_samples", "polyseg/dependence_effective_samples"),
                ("polyseg_weighted_effective_samples", "polyseg/weighted_effective_samples"),
                ("polyseg_iid_cluster_radius_ratio", "polyseg/iid_cluster_radius_ratio"),
                ("polyseg_iid_cluster_radius_ratio_upper", "polyseg/iid_cluster_radius_ratio_upper"),
                ("polyseg_chi_hat", "polyseg/chi_hat"),
                ("polyseg_hac_lag", "polyseg/hac_lag"),
                ("polyseg_dependence_diagnostic_oof", "polyseg/dependence_diagnostic_oof"),
                ("polyseg_dependence_residual_rms", "polyseg/dependence_residual_rms"),
                ("polyseg_dependence_radius_multiplier", "polyseg/dependence_radius_multiplier"),
                ("polyseg_dependence_radius_multiplier_pre_update", "polyseg/dependence_radius_multiplier_pre_update"),
                ("polyseg_dependence_radius_multiplier_post_update", "polyseg/dependence_radius_multiplier_post_update"),
                ("polyseg_confidence_radius_pre_update", "polyseg/confidence_radius_pre_update"),
                ("polyseg_confidence_radius_post_update", "polyseg/confidence_radius_post_update"),
                ("polyseg_dependence_state_batches", "polyseg/dependence_state_batches"),
                ("polyseg_dependence_logistic_score", "polyseg/dependence_logistic_score"),
                ("polyseg_dependence_persistent_oof", "polyseg/dependence_persistent_oof"),
                ("polyseg_dependence_history_trajectories", "polyseg/dependence_history_trajectories"),
            ):
                if source_key in data.non_tensor_batch:
                    data.meta_info.setdefault("polyseg_metrics", {})[metric_key] = float(
                        np.asarray(data.non_tensor_batch[source_key], dtype=np.float32).mean()
                    )
            for source_key, metric_key in (
                ("polyseg_adaptive_q", "polyseg/adaptive_q"),
                ("polyseg_adaptive_m", "polyseg/adaptive_m"),
                ("polyseg_adaptive_planned_cost", "polyseg/adaptive_planned_cost"),
                ("polyseg_adaptive_compute_cost", "polyseg/adaptive_compute_cost"),
                ("polyseg_adaptive_actual_cost", "polyseg/adaptive_actual_cost"),
                ("polyseg_adaptive_remaining_budget", "polyseg/adaptive_remaining_budget"),
                ("polyseg_adaptive_fallback_count", "polyseg/adaptive_fallback_count"),
                ("segment_feedback_fallback_count", "polyseg/feedback_fallback_count"),
            ):
                if source_key in data.non_tensor_batch:
                    values = np.asarray(data.non_tensor_batch[source_key], dtype=np.float32)
                    values = values[np.isfinite(values)]
                    if values.size:
                        data.meta_info.setdefault("polyseg_metrics", {})[metric_key] = float(values.mean())
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]
        # Preserve GDPO's existing contract; custom estimators opt in by signature.
        for name, value in (("non_tensor_batch", data.non_tensor_batch), ("batch", data.batch)):
            if adv_estimator in (AdvantageEstimator.GDPO, "gdpo") or _accepts_metadata_keyword(adv_estimator_fn, name):
                adv_kwargs[name] = value
        # Add sum_pi_squared for Optimal Token Baseline
        if adv_estimator in (AdvantageEstimator.OPTIMAL_TOKEN_BASELINE, AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE):
            # Check if sum_pi_squared is available
            assert "sum_pi_squared" in data.batch, (
                "Step-dependent optimal baseline requires sum_pi_squared from actor. "
                "Please set actor.calculate_sum_pi_squared=True in config."
            )
            adv_kwargs["sum_pi_squared"] = data.batch["sum_pi_squared"]
            # old_log_probs needed for path-variance proxy: w_t = 1 - 2*exp(old_log_probs) + sum_pi_squared
            adv_kwargs["old_log_probs"] = data.batch["old_log_probs"]
            # Get pre-computed rollout IS weights if available
            rollout_is_weights = data.batch.get("rollout_is_weights", None)
            adv_kwargs["rollout_is_weights"] = rollout_is_weights

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data
