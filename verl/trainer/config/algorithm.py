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
class RolloutCorrectionConfig(BaseConfig):
    """Configuration for Rollout Correction (addresses off-policy issues in RL training).

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Rollout Correction handles off-policiness from multiple sources:
    1. Policy mismatch: Rollout policy (e.g., vLLM BF16) vs Training policy (e.g., FSDP FP32)
    2. Model update staleness: Rollout data collected from older policy checkpoints
    3. General off-policy scenarios: Any distribution shift between data collection and training

    For more details, see:
    "When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch"
    https://richardli.xyz/rl-collapse

    This typed config replaces the old dict-based approach and provides:
    - Type safety and validation
    - Clear documentation of all parameters
    - Named factory methods for common presets (TIS, MIS, etc.)
    - Sensible defaults

    Args:
        rollout_is (Optional[str]): IS weight aggregation level.
            - None: No IS weights (metrics only)
            - "token": Per-token IS weights (low variance, biased)
            - "sequence": Per-sequence IS weights (unbiased, high variance)
            Default: "sequence"

        rollout_is_threshold (str | float): Threshold specification for IS weighting.
            Typical range: 1.5-5.0 for token level, 2.0-10.0 for sequence level.
            - Single float or float-like string (e.g. ``2.0``): TIS, clamp weights to the upper bound
            - ``"lower_upper"`` string (e.g. ``"0.5_5.0"``): IcePop, zero weights outside [lower, upper]
            Default: 2.0

        rollout_is_batch_normalize (bool): Apply batch normalization to IS weights.
            - True: Normalize IS weights to have mean=1.0 within each batch
            - False: Use raw (truncated) IS weights (standard)
            - Reduces variance by ensuring average weight is 1.0 per batch
            - Only affects IS weight values, not rejection sampling
            Default: False (no batch normalization)

        rollout_rs (Optional[str]): Rejection sampling aggregation modes.
            Accepts a comma-delimited list (duplicates removed) of canonical options implemented in
            ``rollout_corr_helper``:
            - "token_k1": Token-level rejection with ``-log r`` (ratio thresholds supplied via
              ``rollout_rs_threshold`` as ``lower_upper``)
            - "token_k2": Token-level rejection with ``0.5 * (log r)^2`` (upper bound only)
            - "token_k3": Token-level rejection with ``exp(log r) - 1 - log r`` (upper bound only)
            - "seq_sum_k1": Sequence sum of ``-log r`` (ratio bounds)
            - "seq_sum_k2": Sequence sum of rejection with ``0.5 * (log r)^2`` (upper bound only)
            - "seq_sum_k3": Sequence sum of rejection with ``exp(log r) - 1 - log r`` (upper bound only)
            - "seq_mean_k1": Sequence mean of ``-log r`` (ratio bounds)
            - "seq_mean_k2": Sequence mean of rejection with ``0.5 * (log r)^2`` (upper bound only)
            - "seq_mean_k3": Sequence mean of rejection with ``exp(log r) - 1 - log r`` (upper bound only)
            - "seq_max_k2": Sequence max of rejection with ``0.5 * (log r)^2`` (upper bound only)
            - "seq_max_k3": Sequence max of rejection with ``exp(log r) - 1 - log r`` (upper bound only)
            names automatically. Default: None

        rollout_rs_threshold (Optional[Union[str, float]]): Threshold specification for rejection sampling.
            Provide one value per option (single entry is broadcast when multiple options are supplied).
            Ratio-based modes (``*k1``) expect ``lower_upper`` strings; supplying a single float implies
            only the upper ratio bound, with the lower bound inferred as its reciprocal. Divergence modes
            (k2/k3) expect positive upper bounds (float or string). Default: None

        bypass_mode (bool): Operating mode - bypass or decoupled.
            - True: Bypass mode - reuse rollout_log_prob as old_log_prob (2 policies)
              Uses compute_policy_loss_bypass_mode() with loss_type selection
            - False: Decoupled mode - compute old_log_prob separately (3 policies)
              Uses standard PPO loss with IS weight correction
            Default: False (decoupled mode)

        loss_type (str): Loss function type in bypass mode (bypass_mode=True).
            - "reinforce": REINFORCE-style policy gradient with explicit IS weights
              L = -E[w * log π(a|s) * A] where w = π_current / π_rollout
            - "ppo_clip": PPO clipped objective (IS handled by ratio, no explicit weights)
              L = -E[min(r*A, clip(r)*A)] where r = π_current / π_rollout
            Default: "ppo_clip"

        score_centering (bool): Subtract the expected score under the sampler from every token's
            score, see the score centering reference below. Needs the sampler's top-k log-probs
            from the rollout (``actor_rollout_ref.rollout.topk_log_probs``). Automatically aligns
            with the complete sampling support when it is recorded; otherwise uses the recorded
            head and a trainer-proportional tail approximation. Only with
            ``bypass_mode=True``, ``loss_type="reinforce"`` and ``rollout_is`` None or "token".
            Default: False

    Example:
        # Create with defaults
        config = RolloutCorrectionConfig()

        # Decoupled PPO mode presets (3 policies: π_rollout, π_old, π_θ)
        # IS weights correct for gap between π_old and π_rollout
        config = RolloutCorrectionConfig.decoupled_token_is()  # Token-TIS
        config = RolloutCorrectionConfig.decoupled_seq_is()    # Seq-TIS
        config = RolloutCorrectionConfig.decoupled_seq_is_rs() # Seq-MIS
        config = RolloutCorrectionConfig.decoupled_geo_rs()    # Geo-RS (ratio mode)

        # Bypass mode presets (2 policies: π_rollout = π_old, π_θ)
        # loss_type controls the loss function
        # PPO-clip presets (ratio handles IS, so no separate IS weights needed):
        config = RolloutCorrectionConfig.bypass_ppo_clip()              # PPO-clip only
        config = RolloutCorrectionConfig.bypass_ppo_clip_geo_rs()       # PPO-clip + Geo-RS
        config = RolloutCorrectionConfig.bypass_ppo_clip_k3_rs()        # PPO-clip + K3-RS
        # REINFORCE presets (explicit IS weights):
        config = RolloutCorrectionConfig.bypass_pg_is()                 # REINFORCE + Seq-TIS
        config = RolloutCorrectionConfig.bypass_pg_geo_rs()             # REINFORCE + Geo-RS
        config = RolloutCorrectionConfig.bypass_pg_geo_rs_seq_tis()     # REINFORCE + Geo-RS + Seq-TIS
        config = RolloutCorrectionConfig.bypass_pg_geo_rs_token_tis()   # REINFORCE + Geo-RS + Token-TIS
        # Score centering presets (needs rollout.topk_log_probs > 0):
        config = RolloutCorrectionConfig.bypass_pg_sc()                 # REINFORCE + score centering
        config = RolloutCorrectionConfig.bypass_pg_token_tis_sc()       # REINFORCE + Token-TIS + score centering
        config = RolloutCorrectionConfig.bypass_pg_token_icepop_sc()    # REINFORCE + Token-IcePop + score centering

        # Decoupled Geometric ratio presets (length-normalized IS ratio)
        config = RolloutCorrectionConfig.decoupled_geo_rs_seq_tis()           # Decoupled Geo-RS + Seq-TIS
        config = RolloutCorrectionConfig.decoupled_geo_rs_token_tis()         # Decoupled Geo-RS + Token-TIS

        # Decoupled K3 KL Estimator presets (more stable for small KL values)
        config = RolloutCorrectionConfig.decoupled_k3_rs()                    # Decoupled K3-RS
        config = RolloutCorrectionConfig.decoupled_k3_rs_seq_tis()            # Decoupled K3-RS + Seq-TIS
        config = RolloutCorrectionConfig.decoupled_k3_rs_token_tis()          # Decoupled K3-RS + Token-TIS

    Reference:
        Liu, Li, Fu, Wang, Liu, Shen (2025)
        "When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch"
        https://richardli.xyz/rl-collapse

        Marek, Ryabinin (2026)
        "Score Centering Stabilizes Off-policy Reinforcement Learning"
        https://arxiv.org/abs/2609.20807
    """

    rollout_is: Optional[str] = "sequence"
    rollout_is_threshold: str | float = 2.0
    rollout_is_batch_normalize: bool = False
    rollout_rs: Optional[str] = None
    rollout_rs_threshold: Optional[str | float] = None
    bypass_mode: bool = False
    loss_type: str = "ppo_clip"
    score_centering: bool = False

    def __post_init__(self):
        if not self.score_centering:
            return
        if not self.bypass_mode or self.loss_type != "reinforce":
            raise ValueError("score_centering requires bypass_mode=True and loss_type='reinforce'.")
        if self.rollout_is not in (None, "token"):
            raise ValueError("score_centering requires rollout_is=None or rollout_is='token'.")
        if self.rollout_is_batch_normalize:
            raise ValueError("score_centering requires rollout_is_batch_normalize=False.")

    @classmethod
    def decoupled_token_is(cls, threshold: float = 2.0) -> "RolloutCorrectionConfig":
        """Decoupled Mode with Token-level Importance Sampling.

        IS weight correction at token level in decoupled mode (three policies).

        Args:
            threshold (float): Upper threshold for IS weights. Default: 2.0

        Returns:
            RolloutCorrectionConfig configured for decoupled mode with token-level IS
        """
        return cls(rollout_is="token", rollout_is_threshold=threshold, rollout_rs=None)

    @classmethod
    def decoupled_seq_is(cls, threshold: float = 2.0) -> "RolloutCorrectionConfig":
        """Decoupled Mode with Sequence-level Importance Sampling.

        IS weight correction at sequence level in decoupled mode (three policies).

        Args:
            threshold (float): Upper threshold for IS weights. Default: 2.0

        Returns:
            RolloutCorrectionConfig configured for decoupled mode with sequence-level IS
        """
        return cls(rollout_is="sequence", rollout_is_threshold=threshold, rollout_rs=None)

    @classmethod
    def decoupled_token_icepop(
        cls,
        threshold: float = 5.0,
        threshold_lower: float = 0.5,
    ) -> "RolloutCorrectionConfig":
        """Decoupled Mode with exact token-level IcePop.

        Keeping response_mask unchanged and
        zeroing token IS weights outside
        [threshold_lower, threshold].

        Args:
            threshold (float): Upper IcePop bound. Default: 5.0
            threshold_lower (float): Lower IcePop bound. Default: 0.5

        Returns:
            RolloutCorrectionConfig configured for decoupled mode with token-level IcePop
        """
        return cls(rollout_is="token", rollout_is_threshold=f"{threshold_lower}_{threshold}", rollout_rs=None)

    @classmethod
    def decoupled_seq_is_rs(
        cls,
        is_threshold: float = 2.0,
        rs_threshold: Optional[str | float] = "0.5_2.0",
    ) -> "RolloutCorrectionConfig":
        """Decoupled Mode with Sequence-level IS + Rejection Sampling.

        Sequence-level IS with sequence-level rejection sampling in decoupled mode.
        Rejects entire sequences based on sequence-level IS weight.

        Args:
            is_threshold (float): Upper threshold for IS weights. Default: 2.0
            rs_threshold (Optional[Union[str, float]]): Upper threshold for rejection sampling. Default: 0.5_2.0

        Returns:
            RolloutCorrectionConfig configured for decoupled mode with sequence IS + RS
        """
        return cls(
            rollout_is="sequence",
            rollout_is_threshold=is_threshold,
            rollout_rs="seq_sum_k1",
            rollout_rs_threshold=rs_threshold,
        )

    @classmethod
    def decoupled_geo_rs(
        cls,
        rs_threshold: Optional[str | float] = "0.999_1.001",
    ) -> "RolloutCorrectionConfig":
        """Decoupled Mode with Geometric Mean Rejection Sampling (ratio-based).

        Uses geometric mean IS ratio E[log(r)] for rejection sampling at sequence level.
        This is a ratio-based mode (ideal = 0.0) with [lower, upper] threshold bounds.
        Length-normalized but still uses IS ratio semantics.

        Args:
            rs_threshold (Optional[Union[str, float]]): Geometric RS threshold (upper). Default: 0.999_1.001 (±0.1%)

        Returns:
            RolloutCorrectionConfig configured for decoupled mode with Geo-RS
        """
        return cls(
            rollout_is=None,
            rollout_rs="seq_mean_k1",
            rollout_rs_threshold=rs_threshold,
        )

    @classmethod
    def bypass_ppo_clip(cls) -> "RolloutCorrectionConfig":
        """Bypass mode with PPO-clip loss.

        PPO clipped objective in bypass mode. The PPO ratio = π_θ/π_rollout
        already handles IS correction, so no explicit IS weights are applied.

        Skips old_log_prob computation for faster execution (2 policies instead of 3).

        Returns:
            RolloutCorrectionConfig configured for bypass mode with PPO-clip
        """
        return cls(
            rollout_is=None,
            rollout_rs=None,
            bypass_mode=True,
            loss_type="ppo_clip",
        )

    @classmethod
    def bypass_ppo_clip_geo_rs(
        cls,
        rs_threshold: Optional[str | float] = "0.999_1.001",
    ) -> "RolloutCorrectionConfig":
        """Bypass mode with PPO-clip loss and Geometric Mean RS (ratio-based).

        PPO clipped objective in bypass mode with geometric mean IS ratio RS.
        Uses E[log(r)] (ideal = 0.0) with [lower, upper] threshold bounds.

        Args:
            rs_threshold (Optional[Union[str, float]]): Geometric RS threshold (upper). Default: 0.999_1.001 (±0.1%)

        Returns:
            RolloutCorrectionConfig configured for bypass mode with PPO-clip + Geo-RS
        """
        return cls(
            rollout_is=None,
            rollout_rs="seq_mean_k1",
            rollout_rs_threshold=rs_threshold,
            bypass_mode=True,
            loss_type="ppo_clip",
        )

    @classmethod
    def bypass_ppo_clip_k3_rs(
        cls,
        rs_threshold: float = 0.01,
    ) -> "RolloutCorrectionConfig":
        """Bypass mode with PPO-clip loss and K3 Rejection Sampling.

        PPO clipped objective in bypass mode with K3 KL estimator RS to mask outliers.
        K3 is more stable than K1 for small KL values.
        The PPO ratio = π_θ/π_rollout already handles IS correction.

        Args:
            rs_threshold (float): Max allowed K3 divergence. Default: 0.01

        Returns:
            RolloutCorrectionConfig configured for bypass mode with PPO-clip + K3-RS
        """
        return cls(
            rollout_is=None,
            rollout_rs="seq_mean_k3",
            rollout_rs_threshold=rs_threshold,
            bypass_mode=True,
            loss_type="ppo_clip",
        )

    @classmethod
    def bypass_pg_is(cls, threshold: float = 2.0) -> "RolloutCorrectionConfig":
        """Bypass mode with REINFORCE loss and IS Correction.

        Uses REINFORCE loss with explicit IS correction in bypass mode.
        No PPO clipping.

        Args:
            threshold (float): Upper threshold for IS weights. Default: 2.0

        Returns:
            RolloutCorrectionConfig configured for bypass mode with REINFORCE + IS
        """
        return cls(
            rollout_is="sequence",
            rollout_is_threshold=threshold,
            rollout_rs=None,
            bypass_mode=True,
            loss_type="reinforce",
        )

    @classmethod
    def bypass_pg_token_icepop(
        cls,
        threshold: float = 5.0,
        threshold_lower: float = 0.5,
    ) -> "RolloutCorrectionConfig":
        """Bypass mode with REINFORCE loss and exact token-level IcePop.

        Uses explicit IS weights in bypass mode and zeroes out token weights
        outside [threshold_lower, threshold] without modifying response_mask.

        Args:
            threshold (float): Upper IcePop bound. Default: 5.0
            threshold_lower (float): Lower IcePop bound. Default: 0.5

        Returns:
            RolloutCorrectionConfig configured for bypass mode with REINFORCE + token-level IcePop
        """
        return cls(
            rollout_is="token",
            rollout_is_threshold=f"{threshold_lower}_{threshold}",
            rollout_rs=None,
            bypass_mode=True,
            loss_type="reinforce",
        )

    @classmethod
    def bypass_pg_sc(cls) -> "RolloutCorrectionConfig":
        """Bypass mode with REINFORCE loss and score centering, no IS weights.

        Returns:
            RolloutCorrectionConfig configured for bypass mode with REINFORCE + score centering
        """
        return cls(rollout_is=None, rollout_rs=None, bypass_mode=True, loss_type="reinforce", score_centering=True)

    @classmethod
    def bypass_pg_token_tis_sc(cls, threshold: float = 2.0) -> "RolloutCorrectionConfig":
        """Bypass mode with REINFORCE loss, token-level TIS and score centering.

        Args:
            threshold (float): Upper threshold for IS weights. Default: 2.0

        Returns:
            RolloutCorrectionConfig configured for bypass mode with REINFORCE + token-level TIS + score centering
        """
        return cls(
            rollout_is="token",
            rollout_is_threshold=threshold,
            rollout_rs=None,
            bypass_mode=True,
            loss_type="reinforce",
            score_centering=True,
        )

    @classmethod
    def bypass_pg_token_icepop_sc(
        cls,
        threshold: float = 5.0,
        threshold_lower: float = 0.5,
    ) -> "RolloutCorrectionConfig":
        """Bypass mode with REINFORCE loss, token-level IcePop and score centering.

        Args:
            threshold (float): Upper IcePop bound. Default: 5.0
            threshold_lower (float): Lower IcePop bound. Default: 0.5

        Returns:
            RolloutCorrectionConfig configured for bypass mode with REINFORCE + token-level IcePop + score centering
        """
        return cls(
            rollout_is="token",
            rollout_is_threshold=f"{threshold_lower}_{threshold}",
            rollout_rs=None,
            bypass_mode=True,
            loss_type="reinforce",
            score_centering=True,
        )

    @classmethod
    def bypass_pg_geo_rs(
        cls,
        rs_threshold: Optional[str | float] = "0.999_1.001",
    ) -> "RolloutCorrectionConfig":
        """Bypass mode with REINFORCE loss and Geometric Mean RS (ratio-based).

        REINFORCE with geometric mean IS ratio rejection sampling in bypass mode.
        Uses E[log(r)] (ideal = 0.0) with [lower, upper] threshold bounds.

        Args:
            rs_threshold (Optional[Union[str, float]]): Geometric RS threshold (upper). Default: 0.999_1.001 (±0.1%)

        Returns:
            RolloutCorrectionConfig configured for bypass mode with REINFORCE + Geo-RS
        """
        return cls(
            rollout_is=None,
            rollout_rs="seq_mean_k1",
            rollout_rs_threshold=rs_threshold,
            bypass_mode=True,
            loss_type="reinforce",
        )

    @classmethod
    def decoupled_geo_rs_seq_tis(
        cls,
        is_threshold: float = 2.0,
        rs_threshold: Optional[str | float] = "0.999_1.001",
    ) -> "RolloutCorrectionConfig":
        """Decoupled mode with Geometric Mean RS and Sequence-level Truncated IS (ratio-based).

        Combines the Geometric Mean Filter (ratio-based validity check) with
        Clipped Sequence Weight (debiasing). Uses E[log(r)] (ideal = 0.0).

        Args:
            is_threshold (float): Upper threshold for sequence IS weights. Default: 2.0
            rs_threshold (Optional[Union[str, float]]): Geometric RS threshold (upper). Default: 0.999_1.001 (±0.1%)

        Returns:
            RolloutCorrectionConfig configured for Geo-RS-Seq-TIS
        """
        return cls(
            rollout_is="sequence",
            rollout_is_threshold=is_threshold,
            rollout_rs="seq_mean_k1",
            rollout_rs_threshold=rs_threshold,
        )

    @classmethod
    def decoupled_geo_rs_token_tis(
        cls,
        is_threshold: float = 2.0,
        rs_threshold: Optional[str | float] = "0.999_1.001",
    ) -> "RolloutCorrectionConfig":
        """Decoupled mode with Geometric Mean RS and Token-level Truncated IS (ratio-based).

        Combines the Geometric Mean Filter (ratio-based validity check) with
        Token-level IS weights. Uses E[log(r)] (ideal = 0.0).

        Args:
            is_threshold (float): Upper threshold for token IS weights. Default: 2.0
            rs_threshold (Optional[Union[str, float]]): Geometric RS threshold (upper). Default: 0.999_1.001 (±0.1%)

        Returns:
            RolloutCorrectionConfig configured for Geo-RS-Token-TIS
        """
        return cls(
            rollout_is="token",
            rollout_is_threshold=is_threshold,
            rollout_rs="seq_mean_k1",
            rollout_rs_threshold=rs_threshold,
        )

    @classmethod
    def bypass_pg_geo_rs_seq_tis(
        cls,
        is_threshold: float = 2.0,
        rs_threshold: Optional[str | float] = "0.999_1.001",
    ) -> "RolloutCorrectionConfig":
        """Bypass mode with REINFORCE loss, Geo-RS, and Sequence-level IS.

        Combines geometric mean IS ratio rejection with sequence-level IS
        in bypass mode with REINFORCE loss (no PPO clipping).
        Uses E[log(r)] (ideal = 0.0) with [lower, upper] threshold bounds.

        Args:
            is_threshold (float): Upper threshold for sequence IS weights. Default: 2.0
            rs_threshold (Optional[Union[str, float]]): Geometric RS threshold (upper). Default: 0.999_1.001 (±0.1%)

        Returns:
            RolloutCorrectionConfig configured for bypass mode with REINFORCE + Geo-RS + Seq-TIS
        """
        return cls(
            rollout_is="sequence",
            rollout_is_threshold=is_threshold,
            rollout_rs="seq_mean_k1",
            rollout_rs_threshold=rs_threshold,
            bypass_mode=True,
            loss_type="reinforce",
        )

    @classmethod
    def bypass_pg_geo_rs_token_tis(
        cls,
        is_threshold: float = 2.0,
        rs_threshold: Optional[str | float] = "0.999_1.001",
    ) -> "RolloutCorrectionConfig":
        """Bypass mode with REINFORCE loss, Geo-RS, and Token-level IS.

        Combines geometric mean IS ratio rejection with token-level IS weights
        in bypass mode with REINFORCE loss (no PPO clipping).
        Uses E[log(r)] (ideal = 0.0) with [lower, upper] threshold bounds.

        Token-level IS has lower variance but introduces bias.

        Args:
            is_threshold (float): Upper threshold for token IS weights. Default: 2.0
            rs_threshold (Optional[Union[str, float]]): Geometric RS threshold (upper). Default: 0.999_1.001 (±0.1%)

        Returns:
            RolloutCorrectionConfig configured for bypass mode with REINFORCE + Geo-RS + Token-TIS
        """
        return cls(
            rollout_is="token",
            rollout_is_threshold=is_threshold,
            rollout_rs="seq_mean_k1",
            rollout_rs_threshold=rs_threshold,
            bypass_mode=True,
            loss_type="reinforce",
        )

    @classmethod
    def decoupled_k3_rs(
        cls,
        rs_threshold: float = 0.01,
    ) -> "RolloutCorrectionConfig":
        """Decoupled mode with K3 KL Estimator Rejection Sampling.

        Uses K3 KL estimator at sequence level for rejection sampling.
        K3 = E[r - log(r) - 1] where r = π_train/π_rollout.
        More stable than geometric mean for small KL values.

        K3 >= 0 always (equals 0 when policies match exactly).

        Args:
            rs_threshold (float): Max allowed K3 divergence. Default: 0.01
                Typical range: 0.001-0.1

        Returns:
            RolloutCorrectionConfig configured for K3 RS
        """
        return cls(
            rollout_is=None,
            rollout_rs="seq_mean_k3",
            rollout_rs_threshold=rs_threshold,
        )

    @classmethod
    def decoupled_k3_rs_seq_tis(
        cls,
        is_threshold: float = 2.0,
        rs_threshold: float = 0.01,
    ) -> "RolloutCorrectionConfig":
        """Decoupled mode with K3 RS and Sequence-level Truncated IS.

        Combines K3 KL estimator rejection with sequence-level IS weights.
        K3 provides more stable outlier detection than geometric mean.

        Args:
            is_threshold (float): Upper threshold for sequence IS weights. Default: 2.0
            rs_threshold (float): Max allowed K3 divergence. Default: 0.01

        Returns:
            RolloutCorrectionConfig configured for K3-RS-Seq-TIS
        """
        return cls(
            rollout_is="sequence",
            rollout_is_threshold=is_threshold,
            rollout_rs="seq_mean_k3",
            rollout_rs_threshold=rs_threshold,
        )

    @classmethod
    def decoupled_k3_rs_token_tis(
        cls,
        is_threshold: float = 2.0,
        rs_threshold: float = 0.01,
    ) -> "RolloutCorrectionConfig":
        """Decoupled mode with K3 RS and Token-level Truncated IS.

        Combines K3 KL estimator rejection with token-level IS weights.
        K3 provides more stable outlier detection than geometric mean.
        Token-level IS has lower variance but introduces bias.

        Args:
            is_threshold (float): Upper threshold for token IS weights. Default: 2.0
            rs_threshold (float): Max allowed K3 divergence. Default: 0.01

        Returns:
            RolloutCorrectionConfig configured for K3-RS-Token-TIS
        """
        return cls(
            rollout_is="token",
            rollout_is_threshold=is_threshold,
            rollout_rs="seq_mean_k3",
            rollout_rs_threshold=rs_threshold,
        )

    @classmethod
    def disabled(cls) -> "RolloutCorrectionConfig":
        """Disabled - Metrics Only Mode.

        Computes and logs off-policy metrics without applying correction.

        Returns:
            RolloutCorrectionConfig with all correction disabled
        """
        return cls(rollout_is=None, rollout_rs=None)


@dataclass
class AlgoConfig(BaseConfig):
    """Configuration for the algorithm.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        gamma (float): Discount factor for future rewards.
        lam (float): Trade-off between bias and variance in the GAE estimator.
        adv_estimator (str): Advantage estimator type: "gae", "grpo", "reinforce_plus_plus", etc.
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
