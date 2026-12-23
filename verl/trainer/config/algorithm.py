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

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from verl.base_config import BaseConfig
from verl.workers.config.rollout_correction import RolloutCorrectionConfig

__all__ = [
    "AlgoConfig",
    "FilterGroupsConfig",
    "KLControlConfig",
    "RolloutCorrectionConfig",
    "PolySegScienceConfig",
    "PolySegAlgorithmConfig",
]


def _strict_bool(value: Any, name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")


def _strict_int(value: Any, name: str, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _strict_real(value: Any, name: str, *, minimum: float = 0.0, strictly_positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number")
    numeric = float(value)
    if (strictly_positive and numeric <= minimum) or (not strictly_positive and numeric < minimum):
        comparator = ">" if strictly_positive else ">="
        raise ValueError(f"{name} must be {comparator} {minimum}")


@dataclass
class PolySegScienceConfig(BaseConfig):
    """PolySeg-Sci v5 configuration.

    The scalar ``algorithm.polyseg`` fields remain the compatibility path for
    existing experiments.  Setting ``enabled`` activates the vector,
    multi-fidelity audit contract implemented in ``polyseg_sci``; endpoint
    schemas and feature-map files are loaded by the caller and fingerprinted
    into each run sidecar.
    """

    enabled: bool = False
    objective_mode: str = "preference"
    endpoint_schema_path: str = ""
    endpoint_schema_hash: str = ""
    feature_map_path: str = ""
    feature_map_hash: str = ""
    fidelity_feature_map_path: str = ""
    fidelity_feature_map_hash: str = ""
    provider_path: str = ""
    # Where the mutable science round lifecycle executes.  ``worker`` keeps
    # the historical callback path; ``driver`` runs the provider after Ray
    # worker outputs are aggregated so the driver-owned runtime is the single
    # source of predictor/sampler/ledger state.
    execution_owner: str = "worker"
    # Optional harness factory used when a rollout does not embed an explicit
    # ``openai4s_science_round`` spec.  The factory receives a
    # ``ScienceRoundRequest`` and must return the same mapping contract.
    round_factory_path: str = ""
    segment_rule: str = "fixed_action_tokens"
    segment_rule_version: str = "polyseg-sci-causal-boundary-v1"
    max_segments: int = 8
    min_action_tokens: int = 8
    max_action_tokens: int = 512
    require_causal_boundary: bool = True
    representation_source: str = "frozen_hidden_projection"
    projection_dim: int = 8
    normalize_to_unit_interval: bool = True
    feature_normalization: str = "affine"
    quantile_epsilon: float = 0.01
    freeze_before_rl: bool = True
    cross_fit_by: str = "trajectory"
    fit_on_prior_batches: bool = True
    stop_gradient: bool = True
    query_mode: str = "uniform"
    hard_budget: bool = False
    budget_mode: str = "expected"
    min_inclusion_probability: float = 0.0
    record_joint_inclusion_probability: bool = True
    response_model: str = "audited"
    # Research eligibility gates.  Engineering runs may opt out explicitly;
    # research runs must require OOF provenance, a registered gradient metric,
    # and durable restore evidence.
    require_oof: bool = False
    require_research_evidence: bool = False
    require_durable_restore: bool = True
    gradient_metric: str = "frobenius"
    gradient_metric_path: str = ""
    clip_baseline_predictor: bool = False
    baseline_bounds_version: str = "endpoint_schema"
    require_admitted_gradient_sketch: bool = False
    score_sensitivity_mode: str = "caller_supplied_exact"
    gradient_sketch_thresholds_path: str = ""
    train_budget: float | None = None
    ledger_path: str = ""
    predictor_q: int = 2
    predictor_basis: str = "total"
    predictor_ridge_lambda: float = 1.0
    branch_count: int = 1
    require_restore_audit: bool = True
    require_full_state_contract: bool = True
    require_independent_rng: bool = True
    inherit_remaining_execution_budget: bool = True
    fail_closed: bool = True
    policy_update: str = "preference"
    normalize_advantages: bool = False
    endpoint_weights: tuple[float, ...] | None = None
    primary_objective: int | str | None = None
    initial_multipliers: tuple[float, ...] | None = None
    dual_learning_rate: float = 0.01
    allow_dual_bootstrap: bool = False

    def __post_init__(self) -> None:
        for name in ("enabled", "hard_budget", "require_restore_audit", "require_causal_boundary", "normalize_to_unit_interval", "freeze_before_rl", "fit_on_prior_batches", "stop_gradient", "record_joint_inclusion_probability", "require_full_state_contract", "require_independent_rng", "inherit_remaining_execution_budget", "fail_closed", "normalize_advantages", "allow_dual_bootstrap", "require_oof", "require_research_evidence", "require_durable_restore", "clip_baseline_predictor", "require_admitted_gradient_sketch"):
            _strict_bool(getattr(self, name), f"science {name}")
        if self.objective_mode not in {"pareto", "preference", "constraint"}:
            raise ValueError("polyseg science objective_mode is invalid")
        if self.query_mode not in {"uniform", "adaptive", "gradient_risk"}:
            raise ValueError("polyseg science query_mode is invalid")
        if self.feature_normalization not in {"affine", "frozen_quantile_cdf"}:
            raise ValueError("polyseg science feature_normalization is invalid")
        if self.score_sensitivity_mode not in {"caller_supplied_exact", "validated_sketch", "unvalidated_sketch"}:
            raise ValueError("polyseg science score_sensitivity_mode is invalid")
        _strict_real(self.quantile_epsilon, "science quantile_epsilon")
        if not 0 < float(self.quantile_epsilon) < 0.5:
            raise ValueError("science quantile_epsilon must lie in (0, 0.5)")
        if self.budget_mode not in {"hard", "expected"}:
            raise ValueError("polyseg science budget_mode is invalid")
        if self.response_model not in {"audited", "none"}:
            raise ValueError("polyseg science response_model is invalid")
        if self.gradient_metric not in {"frobenius", "identity", "trace"}:
            raise ValueError("polyseg science gradient_metric must be frobenius, identity, or trace")
        if self.execution_owner not in {"worker", "driver"}:
            raise ValueError("polyseg science execution_owner must be worker or driver")
        if not isinstance(self.round_factory_path, str):
            raise ValueError("polyseg science round_factory_path must be a string")
        if self.cross_fit_by not in {"trajectory", "task", "none"}:
            raise ValueError("polyseg science cross_fit_by is invalid")
        if self.representation_source not in {"frozen_hidden_projection", "rollout_features", "registered"}:
            raise ValueError("polyseg science representation_source is invalid")
        _strict_int(self.max_segments, "science max_segments", minimum=1)
        _strict_int(self.min_action_tokens, "science min_action_tokens", minimum=1)
        _strict_int(self.max_action_tokens, "science max_action_tokens", minimum=1)
        if self.max_action_tokens < self.min_action_tokens:
            raise ValueError("science max_action_tokens must be >= min_action_tokens")
        _strict_int(self.projection_dim, "science projection_dim", minimum=1)
        _strict_int(self.predictor_q, "science predictor_q", minimum=0)
        _strict_int(self.branch_count, "science branch_count", minimum=1)
        _strict_real(self.predictor_ridge_lambda, "science predictor_ridge_lambda", strictly_positive=True)
        _strict_real(self.min_inclusion_probability, "science min_inclusion_probability")
        if not 0 <= float(self.min_inclusion_probability) <= 1:
            raise ValueError("science min_inclusion_probability must be in [0,1]")
        if self.train_budget is not None:
            _strict_real(self.train_budget, "science train_budget")
        if not isinstance(self.ledger_path, str):
            raise ValueError("science ledger_path must be a string")
        if not isinstance(self.gradient_metric_path, str):
            raise ValueError("science gradient_metric_path must be a string")
        if not isinstance(self.baseline_bounds_version, str) or not self.baseline_bounds_version:
            raise ValueError("science baseline_bounds_version must be a non-empty string")
        if not isinstance(self.gradient_sketch_thresholds_path, str):
            raise ValueError("science gradient_sketch_thresholds_path must be a string")
        if self.gradient_metric_path and self.gradient_metric not in {"frobenius", "identity", "trace"}:
            raise ValueError("science gradient_metric must use a named fallback when gradient_metric_path is set")
        if not isinstance(self.fidelity_feature_map_path, str) or not isinstance(self.fidelity_feature_map_hash, str):
            raise ValueError("science fidelity feature-map paths and hashes must be strings")
        if self.fidelity_feature_map_hash and not self.fidelity_feature_map_path:
            raise ValueError(
                "science fidelity_feature_map_hash requires fidelity_feature_map_path"
            )
        if self.policy_update not in {"pareto", "preference", "constraint"}:
            raise ValueError("polyseg science policy_update is invalid")
        if self.objective_mode != "preference" and self.policy_update not in {"preference", self.objective_mode}:
            raise ValueError("polyseg science objective_mode and policy_update disagree")
        effective_mode = self.objective_mode
        # ``policy_update`` is the name used by early v4 configs.  Keep it as
        # a compatibility alias when the new objective_mode is left at its
        # default, but reject invalid values and validate the effective mode.
        if self.objective_mode == "preference" and self.policy_update != "preference":
            effective_mode = self.policy_update
        if effective_mode == "constraint" and self.primary_objective is None:
            raise ValueError("constraint science mode requires explicit primary_objective")
        if self.endpoint_weights is not None:
            if not self.endpoint_weights or any(
                isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)) or float(w) < 0
                for w in self.endpoint_weights
            ):
                raise ValueError("science endpoint_weights must be finite and non-negative")
            if sum(float(w) for w in self.endpoint_weights) <= 0:
                raise ValueError("science endpoint_weights must contain a positive weight")
        if self.primary_objective is not None:
            if isinstance(self.primary_objective, bool) or not isinstance(self.primary_objective, (int, str)):
                raise ValueError("science primary_objective must be an endpoint index or endpoint id")
            if isinstance(self.primary_objective, int) and self.primary_objective < 0:
                raise ValueError("science primary_objective must be non-negative")
        if self.initial_multipliers is not None:
            if not self.initial_multipliers or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0
                for value in self.initial_multipliers
            ):
                raise ValueError("science initial_multipliers must be finite and non-negative")
        _strict_real(self.dual_learning_rate, "science dual_learning_rate", strictly_positive=True)


@dataclass
class PolySegAlgorithmConfig(BaseConfig):
    """Configuration exposed at ``algorithm.polyseg``."""

    q: int = 2
    m: int = 4
    feature_dim: int = 4
    # Fixed rollout horizon used to normalize macro-state features.  Keeping
    # this independent of per-batch padding makes the feature-map contract
    # stable across ragged responses and validation batches.
    feature_horizon: int | None = None
    use_polynomial_critic: bool = False
    critic_type: str = "polynomial"
    mlp_hidden_dim: int = 32
    mlp_learning_rate: float = 0.05
    mlp_steps: int = 100
    # Target used by the frozen polynomial critic.  ``return`` follows the
    # macro Bellman/Monte-Carlo target from paper_methods.md; ``value`` is a
    # compatibility mode for older experiments that smooths transformer
    # value predictions instead.
    polynomial_target: str = "return"
    basis: str = "total"
    normalized_basis: bool = False
    feedback: str = "sum"
    reward_route: str = "macro"
    ridge_lambda: float = 1.0
    logistic_l2: float = 1.0
    normalize_advantages: bool = True
    segment_cost: float = 1.0
    budget: int | None = None
    # Declared critic-side compute cost per polynomial feature and segment.
    # Kept separate from verifier/suffix feedback cost for resource-matched
    # selector experiments.
    critic_compute_cost: float = 0.0
    compute_budget: float | None = None
    smoothness_s: float = 2.0
    stat_exponent_u: float = 1.0
    approx_exponent_v: float = 1.0
    segment_exponent_gamma: float = 1.0
    dependence_chi: float = 1.0
    stat_constant: float = 1.0
    approx_constant: float = 1.0
    segment_constant: float = 1.0
    cost_penalty: float = 0.0
    use_confidence_bonus: bool = False
    reward_confidence_beta: float = 1.0
    transition_confidence_beta: float = 1.0
    confidence_delta: float = 0.05
    use_formal_confidence_radius: bool = False
    bellman_closure_tolerance: float = 0.0
    use_transition_estimator: bool = False
    transition_ridge_lambda: float = 1.0
    transition_backup_iterations: int = 1
    # Macro-critic observation weighting for variable-length agentic segments.
    critic_weighting: str = "duration"
    # Bounded prior trajectory history for persistent prequential OOF
    # dependence diagnostics.
    dependence_history_limit: int = 128

    # Independent checkpointable identity for confidence/dependence state.
    dependence_state_id: str = ""

    accumulate_estimator: bool = False
    estimator_state_id: str = ""
    science: PolySegScienceConfig = field(default_factory=PolySegScienceConfig)


@dataclass
class KLControlConfig(BaseConfig):
    """Configuration for KL control.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        type (str): Type of KL control. Can be "fixed" or "adaptive".
        kl_coef (float): Initial coefficient for KL penalty.
        horizon (int): Horizon value for adaptive controller.
        target_kl (float): Target KL divergence for adaptive controller.
    """

    type: str = "fixed"
    kl_coef: float = 0.001
    horizon: int = 10000
    target_kl: float = 0.1


@dataclass
class FilterGroupsConfig(BaseConfig):
    """Configuration for filter groups (used in DAPO and Entropy).

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        enable (bool): Whether to enable filter groups.
        metric (Optional[str]): Metric to use for filtering. "reward" selects the canonical pre-KL reward from
            rm_scores; "acc", "score", "seq_reward", etc. select a reward_extra_info field.
        max_num_gen_batches (int): Non-positive values mean no upper limit.
        max_inflight_gen_batches (int): Maximum Sync DAPO prompt batches concurrently pending or running,
            measured in ``data.train_batch_size`` units.
    """

    enable: bool = False
    metric: Optional[str] = None
    max_num_gen_batches: int = 0
    max_inflight_gen_batches: int = 1


@dataclass
class AlgoConfig(BaseConfig):
    """Configuration for the algorithm.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        gamma (float): Discount factor for future rewards.
        lam (float): Trade-off between bias and variance in the GAE estimator.
        adv_estimator (str): Advantage estimator type: "gae", "grpo", "reinforce_plus_plus", etc.
        adv_extra_fields (list[str]): Additional top-level TransferQueue fields fetched by V1 for advantage estimation.
        norm_adv_by_std_in_grpo (bool): Whether to normalize advantages by std (specific to GRPO).
        use_kl_in_reward (bool): Whether to enable in-reward KL penalty.
        kl_penalty (str): How to estimate KL divergence: "kl", "abs", "mse", "low_var_kl", or "full".
        kl_ctrl (KLControlConfig): KL control configuration.
        use_pf_ppo (bool): Whether to enable preference feedback PPO.
        pf_ppo (dict[str, Any]): Preference feedback PPO settings.
        filter_groups (Optional[FilterGroupsConfig]): Filter groups configuration, used in DAPO and Entropy
        rollout_correction (Optional[RolloutCorrectionConfig]): Rollout Correction configuration.
            Addresses off-policy issues from policy mismatch, model staleness, and general distribution shifts.

            Set to None to disable entirely. Use factory methods for common presets:
            - RolloutCorrectionConfig.decoupled_token_is() - Decoupled mode with token-level IS
            - RolloutCorrectionConfig.decoupled_seq_is() - Decoupled mode with sequence-level IS
            - RolloutCorrectionConfig.decoupled_seq_is_rs() - Decoupled mode with sequence IS + RS
            - RolloutCorrectionConfig.decoupled_k1_rs() - Decoupled mode with K1-RS (divergence)
            - RolloutCorrectionConfig.decoupled_geo_rs() - Decoupled mode with Geo-RS (ratio)
            - RolloutCorrectionConfig.bypass_ppo_clip() - Bypass mode with PPO-clip
            - RolloutCorrectionConfig.bypass_ppo_clip_k1_rs() - Bypass mode with PPO-clip + K1-RS
            - RolloutCorrectionConfig.bypass_pg_is() - Bypass mode with REINFORCE + IS
            - RolloutCorrectionConfig.bypass_pg_k1_rs() - Bypass mode with REINFORCE + K1-RS

            For backward compatibility, you can still pass a dict, which will be converted to
            RolloutCorrectionConfig automatically.
    """

    gamma: float = 1.0
    lam: float = 1.0
    adv_estimator: str = "gae"
    adv_extra_fields: list[str] = field(default_factory=list)
    norm_adv_by_std_in_grpo: bool = True
    use_kl_in_reward: bool = False
    kl_penalty: str = "kl"
    kl_ctrl: KLControlConfig = field(default_factory=KLControlConfig)
    use_pf_ppo: bool = False
    pf_ppo: dict[str, Any] = field(default_factory=dict)
    filter_groups: Optional[FilterGroupsConfig] = None
    # Rollout Correction: corrects off-policy issues (policy mismatch, model staleness, distribution shifts)
    # Set to None to disable, use RolloutCorrectionConfig presets (e.g., .tis(), .mis()), or pass dict
    rollout_correction: Optional[RolloutCorrectionConfig] = None
    # GDPO (Group reward-Decoupled Normalization Policy Optimization) settings.
    # gdpo_reward_keys: keys in non_tensor_batch (from compute_score's return dict) that
    #   correspond to individual reward dimensions, e.g. ["format_reward", "accuracy_reward"].
    # gdpo_reward_weights: per-dimension weights for aggregation (default: equal weights).
    gdpo_reward_keys: Optional[list[str]] = None
    gdpo_reward_weights: Optional[list[float]] = None
    polyseg: PolySegAlgorithmConfig = field(default_factory=PolySegAlgorithmConfig)
