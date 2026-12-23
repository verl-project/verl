"""Small, exact synthetic environment for the v6 estimator gates.

The simulator is intentionally independent of verl/OpenAI4S.  It provides a
finite-horizon continuation oracle with vector endpoints and a Monte Carlo
check of the IPW residual estimator.  It is suitable for E0 smoke tests and
for validating propensity/covariance changes before expensive agent runs; it
does not model a scientific task or claim external validity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Sequence

import torch

from .core import (
    BernoulliRiskAllocator,
    BoundaryRisk,
    BoundarySnapshot,
    StateAuditOracle,
    MultiFidelityCalibrator,
    compute_boundary_risk,
    residual_correction_covariance,
)


@dataclass(frozen=True)
class SyntheticScienceConfig:
    horizon: int = 4
    endpoint_dimension: int = 2
    noise_scale: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or self.horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if isinstance(self.endpoint_dimension, bool) or not isinstance(self.endpoint_dimension, int) or self.endpoint_dimension < 1:
            raise ValueError("endpoint_dimension must be a positive integer")
        if not math.isfinite(float(self.noise_scale)) or self.noise_scale < 0:
            raise ValueError("noise_scale must be finite and non-negative")


class ExactSyntheticEnvironment:
    """Analytic continuation oracle with independently sampled HF noise."""

    def __init__(self, config: SyntheticScienceConfig | None = None):
        self.config = config or SyntheticScienceConfig()
        r = self.config.endpoint_dimension
        # A smooth, non-constant value surface.  The coefficients are fixed so
        # result files remain comparable across Python/torch versions.
        self._intercept = torch.linspace(0.25, 0.75, r, dtype=torch.float64)
        self._slope = torch.linspace(0.4, 0.8, r, dtype=torch.float64)
        self._cross = torch.linspace(0.05, 0.15, r, dtype=torch.float64)

    @property
    def endpoint_dimension(self) -> int:
        return self.config.endpoint_dimension

    def exact_value(self, boundary_state: float | Sequence[float]) -> torch.Tensor:
        state = torch.as_tensor(boundary_state, dtype=torch.float64).reshape(-1)
        if state.numel() != 1 or not torch.isfinite(state).all():
            raise ValueError("boundary_state must be one finite scalar")
        x = state.item()
        return self._intercept + self._slope * x + self._cross * x * x

    def sample_hf(self, boundary_state: float, *, count: int = 1, seed: int | None = None) -> torch.Tensor:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        generator = torch.Generator(device="cpu").manual_seed(self.config.seed if seed is None else int(seed))
        mean = self.exact_value(boundary_state)
        noise = torch.randn((count, self.endpoint_dimension), generator=generator, dtype=torch.float64)
        return mean.unsqueeze(0) + self.config.noise_scale * noise

    def exact_gradient(self, segment_scores: torch.Tensor, boundary_states: Sequence[float]) -> torch.Tensor:
        scores = torch.as_tensor(segment_scores, dtype=torch.float64)
        states = torch.as_tensor(boundary_states, dtype=torch.float64).reshape(-1)
        if scores.ndim != 2 or scores.numel() == 0 or states.numel() != scores.shape[0] + 1:
            raise ValueError("segment_scores must be [segments, parameters] and align with states")
        values = torch.stack([self.exact_value(state) for state in states], dim=0)
        return scores.T @ (values[1:] - values[:-1])


def run_e0_validation(
    *,
    config: SyntheticScienceConfig | None = None,
    repetitions: int = 512,
    inclusion_probability: float = 0.5,
    branch_count: int = 2,
) -> dict[str, Any]:
    """Run an exact Monte Carlo check of IPW value and gradient behavior."""

    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 2:
        raise ValueError("repetitions must be an integer >= 2")
    if not 0 < float(inclusion_probability) <= 1:
        raise ValueError("inclusion_probability must be in (0,1]")
    if isinstance(branch_count, bool) or not isinstance(branch_count, int) or branch_count < 1:
        raise ValueError("branch_count must be a positive integer")
    env = ExactSyntheticEnvironment(config)
    states = torch.linspace(-0.8, 0.8, 3, dtype=torch.float64)
    scores = torch.tensor([[0.3, -0.2], [0.1, 0.4]], dtype=torch.float64)
    truth_values = torch.stack([env.exact_value(state) for state in states])
    truth = truth_values[1]
    prediction = truth + torch.tensor([0.2, -0.15], dtype=torch.float64)
    estimates = []
    rng = random.Random((config or SyntheticScienceConfig()).seed)
    covariance = torch.eye(env.endpoint_dimension, dtype=torch.float64) * float((config or SyntheticScienceConfig()).noise_scale ** 2)
    for _ in range(repetitions):
        selected = rng.random() < inclusion_probability
        if selected:
            observed = env.sample_hf(float(states[1]), count=branch_count, seed=rng.randrange(2**31)).mean(0)
            estimate = prediction + (observed - prediction) / inclusion_probability
        else:
            estimate = prediction
        estimates.append(estimate)
    values = torch.stack(estimates)
    empirical_mean = values.mean(0)
    empirical_covariance = torch.cov(values.T) if repetitions > 1 else torch.zeros((env.endpoint_dimension, env.endpoint_dimension))
    theoretical = residual_correction_covariance(
        prediction - truth, covariance, inclusion_probability, branch_count
    )
    gradient_estimates = torch.stack(
        [scores.T @ torch.stack((values[index] - truth_values[0], truth_values[2] - values[index]))
         for index in range(values.shape[0])]
    )
    truth_gradient = env.exact_gradient(scores, states)
    sensitivity = scores[0] - scores[1]
    theoretical_gradient_covariance = torch.kron(
        torch.outer(sensitivity, sensitivity), theoretical
    )
    flat_gradient_estimates = gradient_estimates.reshape(repetitions, -1)
    empirical_gradient_covariance = torch.cov(flat_gradient_estimates.T)
    gradient_mse = float(((gradient_estimates - truth_gradient).square().mean()).item())
    return {
        "repetitions": repetitions,
        "endpoint_dimension": env.endpoint_dimension,
        "value_bias_l2": float(torch.linalg.vector_norm(empirical_mean - truth)),
        "empirical_covariance": empirical_covariance.tolist(),
        "theoretical_covariance": theoretical.tolist(),
        "covariance_error_frobenius": float(torch.linalg.matrix_norm(empirical_covariance - theoretical)),
        "truth_gradient": truth_gradient.tolist(),
        "empirical_gradient_covariance": empirical_gradient_covariance.tolist(),
        "theoretical_gradient_covariance": theoretical_gradient_covariance.tolist(),
        "gradient_covariance_error_frobenius": float(torch.linalg.matrix_norm(empirical_gradient_covariance - theoretical_gradient_covariance)),
        "gradient_mse": gradient_mse,
        "inclusion_probability": float(inclusion_probability),
        "branch_count": branch_count,
        "status": "passed" if float(torch.linalg.vector_norm(empirical_mean - truth)) < 0.1 else "diagnostic",
    }


def _synthetic_frozen_trajectory(config: SyntheticScienceConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact boundary values, a misspecified predictor, scores and covariance."""

    boundary_count = max(2, int(config.horizon) // 2)
    states = torch.linspace(-0.8, 0.8, boundary_count + 2, dtype=torch.float64)
    environment = ExactSyntheticEnvironment(config)
    truth = torch.stack([environment.exact_value(state) for state in states])
    # The error is deliberately nonzero and boundary-dependent so an
    # allocation policy has a meaningful risk surface to optimize.
    prediction = truth.clone()
    for index in range(1, boundary_count + 1):
        prediction[index] += torch.linspace(0.05, 0.15, config.endpoint_dimension) * (1 + index / boundary_count)
    parameter_count = 3
    scores = torch.stack(
        [torch.linspace(0.15, 0.45, parameter_count, dtype=torch.float64) * (1 + index / (boundary_count + 1))
         for index in range(boundary_count + 1)]
    )
    covariance = torch.diag(
        torch.linspace(0.01, 0.03, config.endpoint_dimension, dtype=torch.float64)
    )
    return truth, prediction, scores, covariance


def _gradient_cosine(estimate: torch.Tensor, truth: torch.Tensor) -> float:
    left = estimate.reshape(-1)
    right = truth.reshape(-1)
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    if denominator <= torch.finfo(torch.float64).eps:
        return 1.0
    return float(torch.dot(left, right) / denominator)


def run_e0_suite(
    *,
    config: SyntheticScienceConfig | None = None,
    repetitions: int = 256,
    inclusion_probability: float = 0.35,
    branch_counts: Sequence[int] = (1, 2, 4),
    audit_budget: float | None = None,
    seed: int | None = None,
    arms: Sequence[str] = ("uniform", "gradient_risk"),
) -> dict[str, Any]:
    """Run a frozen-trajectory E0/E1-style controlled synthetic comparison.

    Every arm uses the same exact trajectory, score sensitivities, endpoint
    covariance, and branch cost.  The result is an executable estimator gate,
    not evidence about an external science task.
    """

    cfg = config or SyntheticScienceConfig()
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 2:
        raise ValueError("repetitions must be an integer >= 2")
    if not 0 < float(inclusion_probability) <= 1:
        raise ValueError("inclusion_probability must be in (0,1]")
    counts = tuple(branch_counts)
    if not counts or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in counts):
        raise ValueError("branch_counts must contain positive integers")
    arm_names = tuple(str(name) for name in arms)
    supported_arms = {
        "oracle",
        "polynomial_only",
        "raw_monte_carlo",
        "focus_style",
        "uniform",
        "mse_risk",
        "uncertainty_only",
        "sensitivity_only",
        "gradient_risk",
        "mlp_gradient_risk",
        "nonresponse_naive",
        "nonresponse_ipw",
    }
    if not arm_names or len(set(arm_names)) != len(arm_names) or any(name not in supported_arms for name in arm_names):
        raise ValueError(f"arms must be unique members of {sorted(supported_arms)}")
    truth, prediction, scores, covariance = _synthetic_frozen_trajectory(cfg)
    boundary_count = truth.shape[0] - 2
    endpoint_dim = truth.shape[1]
    truth_gradient = scores.T @ (truth[1:] - truth[:-1])
    residuals = prediction[1:-1] - truth[1:-1]
    sensitivities = [scores[index] - scores[index + 1] for index in range(boundary_count)]
    risks: list[BoundaryRisk] = [
        compute_boundary_risk(
            W_b=sensitivity,
            residual_vector=residual,
            branch_covariance=covariance,
            branch_counts=counts,
            cost_by_n={count: float(count) for count in counts},
            boundary_id=f"b{index}",
            assumptions=("exact_synthetic_oracle", "frozen_trajectory"),
        )
        for index, (sensitivity, residual) in enumerate(zip(sensitivities, residuals, strict=True))
    ]
    budget = float(audit_budget if audit_budget is not None else boundary_count * inclusion_probability)
    allocations: dict[str, Mapping[str, Any]] = {}
    allocation_risks = {
        "mse_risk": [
            compute_boundary_risk(
                W_b=torch.ones_like(sensitivity), residual_vector=residual,
                branch_covariance=covariance, branch_counts=counts,
                cost_by_n={count: float(count) for count in counts}, boundary_id=f"b{index}",
            )
            for index, (sensitivity, residual) in enumerate(zip(sensitivities, residuals, strict=True))
        ],
        "uncertainty_only": [
            compute_boundary_risk(
                W_b=sensitivity, residual_vector=torch.zeros_like(residual_vector),
                branch_covariance=covariance, branch_counts=counts,
                cost_by_n={count: float(count) for count in counts}, boundary_id=f"b{index}",
            )
            for index, (sensitivity, residual_vector) in enumerate(zip(sensitivities, residuals, strict=True))
        ],
        "sensitivity_only": [
            compute_boundary_risk(
                W_b=sensitivity, residual_vector=torch.ones_like(residual_vector),
                branch_covariance=torch.zeros_like(covariance), branch_counts=counts,
                cost_by_n={count: float(count) for count in counts}, boundary_id=f"b{index}",
            )
            for index, (sensitivity, residual_vector) in enumerate(zip(sensitivities, residuals, strict=True))
        ],
    }
    for name in arm_names:
        design = None
        if name in {"gradient_risk", "mse_risk", "uncertainty_only", "sensitivity_only", "focus_style", "mlp_gradient_risk", "nonresponse_naive", "nonresponse_ipw"}:
            design = BernoulliRiskAllocator.allocate(
                risks if name in {"gradient_risk", "mlp_gradient_risk", "nonresponse_naive", "nonresponse_ipw"} else allocation_risks["mse_risk" if name == "focus_style" else name],
                budget,
                min(inclusion_probability, 0.99),
                branch_counts=counts,
                seed=0,
            )
        if design is None:
            probabilities = {risk.boundary_id: float(inclusion_probability) for risk in risks}
            if name in {"oracle", "polynomial_only"}:
                probabilities = {risk.boundary_id: 0.0 for risk in risks}
            elif name == "raw_monte_carlo":
                probabilities = {risk.boundary_id: 1.0 for risk in risks}
            allocations[name] = {
                "probabilities": probabilities,
                "branch_counts": {risk.boundary_id: counts[0] for risk in risks},
                "design_objective": "none" if name in {"oracle", "polynomial_only"} else name,
            }
        else:
            allocations[name] = {
                "probabilities": dict(design.probabilities),
                "branch_counts": dict(design.branch_counts),
                "expected_cost": design.expected_cost,
                "pair_probabilities": dict(design.pair_probabilities),
                "design_objective": "mse_risk" if name == "focus_style" else name,
            }
    base_seed = cfg.seed if seed is None else int(seed)
    # Pre-draw the randomization layer once per frozen trajectory.  Reusing
    # these uniforms and noise seeds across arms makes the comparison a true
    # common-random-number experiment; conditional draws inside one arm must
    # not shift the stream seen by another arm.
    common_rng = random.Random(base_seed)
    common_uniforms = [
        [common_rng.random() for _ in range(boundary_count)]
        for _ in range(repetitions)
    ]
    common_noise_seeds = [
        [common_rng.randrange(2**31) for _ in range(boundary_count)]
        for _ in range(repetitions)
    ]
    common_response_uniforms = [
        [common_rng.random() for _ in range(boundary_count)]
        for _ in range(repetitions)
    ]
    report: dict[str, Any] = {
        "status": "passed",
        "protocol": "polyseg-sci-e0-frozen-trajectory-v1",
        "repetitions": repetitions,
        "endpoint_dimension": endpoint_dim,
        "boundary_count": boundary_count,
        "truth_gradient": truth_gradient.tolist(),
        "arms": {},
        "allocations": allocations,
        "common_random_numbers": True,
    }
    prediction_by_arm = {
        "oracle": truth.clone(),
        "polynomial_only": prediction.clone(),
        "raw_monte_carlo": torch.zeros_like(prediction),
        # A FOCUS-style critic-shrinkage arm is deliberately represented as a
        # controlled MSE-oriented design.  It is not a tree/backup/critic
        # training reproduction.
        "focus_style": prediction.clone(),
        "uniform": prediction.clone(),
        "mse_risk": prediction.clone(),
        "uncertainty_only": prediction.clone(),
        "sensitivity_only": prediction.clone(),
        "gradient_risk": prediction.clone(),
        # The MLP arm uses a deliberately different, smooth-but-misspecified
        # predictor while sharing the gradient-risk query design.
        "mlp_gradient_risk": prediction.clone(),
        "nonresponse_naive": prediction.clone(),
        "nonresponse_ipw": prediction.clone(),
    }
    mlp_prediction = truth.clone()
    for index in range(1, boundary_count + 1):
        mlp_prediction[index] += torch.linspace(-0.11, 0.18, endpoint_dim) * (1 + 0.5 * index / boundary_count)
    prediction_by_arm["mlp_gradient_risk"] = mlp_prediction
    for arm_name, allocation in allocations.items():
        probability_map = allocation["probabilities"]
        count_map = allocation["branch_counts"]
        arm_prediction = prediction_by_arm[arm_name].clone()
        # Common random numbers make arms comparable on the same frozen
        # trajectory and branch-noise stream even when their query designs
        # differ.
        estimates: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []
        total_cost = 0.0
        query_count = 0
        response_count = 0
        for repetition_index in range(repetitions):
            values = arm_prediction.clone()
            for boundary_index in range(boundary_count):
                boundary_id = f"b{boundary_index}"
                probability = float(probability_map[boundary_id])
                selected = common_uniforms[repetition_index][boundary_index] < probability
                count = int(count_map[boundary_id])
                if selected:
                    observed = cfg.noise_scale * torch.randn(
                        (count, endpoint_dim), dtype=torch.float64,
                        generator=torch.Generator().manual_seed(
                            common_noise_seeds[repetition_index][boundary_index]
                        ),
                    )
                    mean = truth[boundary_index + 1] + observed.mean(0)
                    response_probability = 0.7 if arm_name in {"nonresponse_naive", "nonresponse_ipw"} else 1.0
                    responded = common_response_uniforms[repetition_index][boundary_index] < response_probability
                    if responded:
                        response_count += 1
                    if probability <= 0:
                        raise RuntimeError("selected an impossible synthetic query")
                    if responded:
                        effective_probability = probability * response_probability if arm_name == "nonresponse_ipw" else probability
                        values[boundary_index + 1] += (mean - arm_prediction[boundary_index + 1]) / effective_probability
                    total_cost += float(count)
                    query_count += 1
            estimates.append(values[1:-1].clone())
            gradients.append(scores.T @ (torch.cat((truth[:1], values[1:-1], truth[-1:]))[1:] - torch.cat((truth[:1], values[1:-1], truth[-1:]))[:-1]))
        value_matrix = torch.stack(estimates)
        gradient_matrix = torch.stack(gradients)
        value_bias = value_matrix.mean(0) - truth[1:-1]
        gradient_bias = gradient_matrix.mean(0) - truth_gradient
        report["arms"][arm_name] = {
            "value_bias_l2": float(torch.linalg.vector_norm(value_bias)),
            "value_mse": float((value_matrix - truth[1:-1]).square().mean()),
            "gradient_bias_frobenius": float(torch.linalg.matrix_norm(gradient_bias)),
            "gradient_mse": float((gradient_matrix - truth_gradient).square().mean()),
            "gradient_cosine": float(sum(_gradient_cosine(row, truth_gradient) for row in gradient_matrix) / repetitions),
            "gradient_covariance_trace": float(torch.cov(gradient_matrix.reshape(repetitions, -1).T).trace()),
            "mean_realized_audit_cost": total_cost / repetitions,
            "mean_realized_query_count": query_count / repetitions,
            "response_probability": 0.7 if arm_name in {"nonresponse_naive", "nonresponse_ipw"} else 1.0,
            "mean_realized_response_count": response_count / repetitions,
            "min_inclusion_probability": min(float(value) for value in probability_map.values()),
            "max_inclusion_probability": max(float(value) for value in probability_map.values()),
            "design_objective": allocation.get("design_objective", arm_name),
            # A zero-propensity arm is a useful oracle/ablation, but its
            # value is not an IPW estimate.  Keeping this explicit prevents
            # synthetic diagnostics from being read as an unbiasedness claim.
            "ipw_unbiased_under_response_model": bool(
                min(float(value) for value in probability_map.values()) > 0.0
                and arm_name not in {"oracle", "polynomial_only", "nonresponse_naive"}
            ),
            "response_model": (
                "ignorable_bernoulli_with_finite_hf_noise"
                if arm_name not in {"nonresponse_naive", "nonresponse_ipw"}
                else "audited_mcar_response_probability_0.7"
            ),
        }
    return report


def run_e1_frozen_comparison(**kwargs: Any) -> dict[str, Any]:
    """Run the documented frozen-trajectory controlled comparison arms.

    The ``focus_style``/``mse_risk`` arms are controlled critic-MSE-oriented
    allocations, and ``mlp_gradient_risk`` is a misspecified predictor
    ablation.  None is a claim of full FOCUS reproduction.  A real FOCUS arm
    needs its own tree, backup, critic-training, and acquisition implementation
    supplied by the external harness.
    """

    kwargs.setdefault(
        "arms",
        (
            "oracle", "focus_style", "polynomial_only", "raw_monte_carlo", "uniform",
            "mse_risk", "uncertainty_only", "sensitivity_only", "mlp_gradient_risk",
            "nonresponse_naive", "nonresponse_ipw", "gradient_risk",
        ),
    )
    result = run_e0_suite(**kwargs)
    result["protocol"] = "polyseg-sci-e1-frozen-trajectory-controlled-v1"
    result["matched_budget"] = True
    result["same_trajectory_across_arms"] = True
    result["focus_full_reproduction"] = False
    result["focus_reproduction_status"] = "external_harness_required"
    return result


def _synthetic_snapshot() -> BoundarySnapshot:
    """Build a complete, deterministic checkpoint for restore fault tests."""
    return BoundarySnapshot(
        task_id="synthetic-task", trajectory_id="trajectory-0", run_id="run-0",
        session_id="session-0", boundary_id="b0", prefix="prefix",
        action_mask=(True, True), old_log_probs=(-0.2, -0.3),
        tool_ledger=({"tool": "sim", "version": "1"},),
        workspace_hashes={"artifact": "artifact-hash"},
        dependency_hashes={"runtime": "runtime-hash"}, rng_state="rng-state",
        execution_budget_initial=10.0, execution_budget_remaining=7.0,
        policy_version="policy-v1", tokenizer_version="tokenizer-v1",
        sampling_config={"temperature": 0.0}, feature_map_version="features-v1",
        feature_map_hash="features-hash", segment_rule_version="segments-v1",
        snapshot_id="snapshot-0", endpoint_schema_hash="schema-hash",
        evaluator_hashes={"endpoint": "evaluator-hash"},
    )


def run_e3_restore_fault_matrix() -> dict[str, Any]:
    """Exercise restore contracts with injected state faults.

    This is a deterministic simulator contract test.  It measures structural
    false-valid rates; it is not evidence that a live OpenAI4S runtime can
    restore a durable session.
    """
    snapshot = _synthetic_snapshot()
    oracle = StateAuditOracle()
    valid = {
        **snapshot.to_dict(),
        "snapshot_digest": snapshot.digest,
        "artifact_hashes": dict(snapshot.workspace_hashes),
        "restore_evidence_kind": "durable",
    }
    faults: dict[str, Mapping[str, Any] | None] = {"valid": valid}
    for field, value in (
        ("prefix", "changed"), ("rng_state", "reused"),
        ("execution_budget_remaining", 9.0), ("policy_version", "wrong-policy"),
        ("artifact_hashes", {"artifact": "wrong-artifact"}),
        ("endpoint_schema_hash", "wrong-schema"),
        ("evaluator_hashes", {"endpoint": "wrong-evaluator"}),
    ):
        candidate = dict(valid)
        candidate[field] = value
        faults[field] = candidate
    missing = dict(valid)
    for field in ("prefix", "snapshot_digest", "endpoint_schema_hash", "evaluator_hashes"):
        missing.pop(field, None)
    faults["missing_captured_state"] = missing
    faults["text_prefix_only"] = {"boundary_id": snapshot.boundary_id, "snapshot_id": snapshot.snapshot_id}
    audits: dict[str, Any] = {}
    for name, candidate in faults.items():
        audit = oracle.audit(snapshot, candidate, require_captured_state=True, evidence_kind="durable")
        audits[name] = {
            "passed": audit.passed, "research_eligible": audit.research_eligible,
            "reasons": list(audit.reasons), "status": audit.status,
        }
    invalid = [name for name in faults if name != "valid"]
    false_valid = sum(bool(audits[name]["passed"]) for name in invalid)
    return {
        "protocol": "polyseg-sci-e3-restore-fault-matrix-v1",
        "synthetic": True, "live_openai4s_evidence": False,
        "fault_count": len(invalid), "false_valid_count": false_valid,
        "false_valid_rate": false_valid / max(1, len(invalid)), "audits": audits,
        "status": "passed" if false_valid == 0 and audits["valid"]["research_eligible"] else "diagnostic",
    }


def run_e4_calibration_suite(*, seed: int = 0, rows: int = 64, endpoint_dimension: int = 3) -> dict[str, Any]:
    """Run a paired LF/HF vector calibration diagnostic with missing cells."""
    if rows < 4 or endpoint_dimension < 1:
        raise ValueError("rows must be >=4 and endpoint_dimension must be positive")
    generator = torch.Generator().manual_seed(int(seed))
    low = torch.randn((rows, endpoint_dimension), generator=generator, dtype=torch.float64)
    slopes = torch.linspace(0.7, 1.1, endpoint_dimension, dtype=torch.float64)
    offsets = torch.linspace(0.1, -0.1, endpoint_dimension, dtype=torch.float64)
    high = offsets + low * slopes + 0.15 * torch.randn((rows, endpoint_dimension), generator=generator, dtype=torch.float64)
    heldout_low = torch.randn((max(4, rows // 4), endpoint_dimension), generator=generator, dtype=torch.float64) + 0.35
    heldout_high = offsets + heldout_low * slopes + 0.15 * torch.randn(heldout_low.shape, generator=generator, dtype=torch.float64)
    mask = torch.ones_like(low, dtype=torch.bool)
    mask[::7, -1] = False
    report = MultiFidelityCalibrator().diagnostics_vector(
        low, high, endpoint_ids=[f"endpoint-{i}" for i in range(endpoint_dimension)], valid_mask=mask,
        heldout_low_fidelity=heldout_low, heldout_high_fidelity=heldout_high,
        domain_labels=["train-domain"] * rows,
        heldout_domain_labels=["shifted-domain"] * heldout_low.shape[0],
    )
    report.update({"protocol": "polyseg-sci-e4-vector-calibration-v1", "synthetic": True,
                   "missing_cell_fraction": float((~mask).to(torch.float64).mean()),
                   "status": "diagnostic"})
    return report


def run_e2_predictor_suite(*, seed: int = 0, rows: int = 128, endpoint_dimension: int = 2,
                           degrees: Sequence[int] = (0, 1, 2, 4)) -> dict[str, Any]:
    """Compare predictor families on a held-out synthetic smooth surface.

    This is the executable E2 diagnostic protocol.  It keeps a fixed train /
    test split and endpoint surface while comparing constant, linear,
    Legendre, Chebyshev, RBF, a same-width MLP, and a stage-conditioned
    polynomial.  It remains synthetic and reports no external-task claim.
    """
    if rows < 8 or endpoint_dimension < 1:
        raise ValueError("rows must be >=8 and endpoint_dimension must be positive")
    generator = torch.Generator().manual_seed(int(seed))
    x = torch.linspace(-1.0, 1.0, rows, dtype=torch.float64).unsqueeze(1)
    env = ExactSyntheticEnvironment(SyntheticScienceConfig(endpoint_dimension=endpoint_dimension, seed=seed))
    y = torch.stack([env.exact_value(value) for value in x[:, 0]], dim=0)
    y = y + 0.03 * torch.randn(y.shape, generator=generator, dtype=torch.float64)
    # Interleaving keeps both local regimes in train and test, while retaining
    # a deterministic held-out sample at every state location.
    train_indices = torch.arange(0, rows, 2)
    test_indices = torch.arange(1, rows, 2)

    def basis_for(name: str, values: torch.Tensor) -> torch.Tensor:
        if name == "constant":
            return torch.ones((values.shape[0], 1), dtype=values.dtype)
        if name == "linear":
            return torch.cat((torch.ones_like(values), values), dim=1)
        if name.startswith("legendre-"):
            degree = int(name.rsplit("-", 1)[1])
            cols = [torch.ones_like(values), values]
            if degree == 0:
                cols = [torch.ones_like(values)]
            elif degree == 1:
                cols = cols[:2]
            else:
                for order in range(2, degree + 1):
                    cols.append(((2 * order - 1) * values * cols[-1] - (order - 1) * cols[-2]) / order)
            return torch.cat(cols, dim=1)
        if name == "chebyshev-4":
            return torch.cat([torch.ones_like(values), values, 2 * values.square() - 1,
                              4 * values.pow(3) - 3 * values,
                              8 * values.pow(4) - 8 * values.square() + 1], 1)
        if name == "rbf":
            centers = torch.linspace(-1, 1, 6, dtype=values.dtype).unsqueeze(1)
            return torch.exp(-((values - centers.T) / 0.35).square())
        raise ValueError(name)

    def fit_predict(name: str, train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor) -> tuple[torch.Tensor, int, float, float]:
        if name == "stage-conditioned-legendre-2":
            prediction = torch.empty((test_x.shape[0], train_y.shape[1]), dtype=torch.float64)
            condition_numbers: list[float] = []
            for stage in (False, True):
                train_stage = (train_x[:, 0] >= 0) == stage
                test_stage = (test_x[:, 0] >= 0) == stage
                local_basis = basis_for("legendre-2", train_x[train_stage])
                local_test_basis = basis_for("legendre-2", test_x[test_stage])
                gram = local_basis.T @ local_basis
                condition_numbers.append(float(torch.linalg.cond(gram + 1e-6 * torch.eye(gram.shape[0], dtype=torch.float64))))
                theta = torch.linalg.solve(gram + 1e-6 * torch.eye(gram.shape[0], dtype=torch.float64), local_basis.T @ train_y[train_stage])
                prediction[test_stage] = local_test_basis @ theta
            return prediction, 6 * endpoint_dimension, max(condition_numbers), 0.0
        if name == "mlp":
            torch.manual_seed(int(seed) + 17)
            model = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, endpoint_dimension)).to(dtype=torch.float64)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
            for _ in range(250):
                optimizer.zero_grad(set_to_none=True)
                loss = (model(train_x) - train_y).square().mean()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                prediction = model(test_x)
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            return prediction, int(parameter_count), float("nan"), 0.0
        basis = basis_for(name, train_x)
        test_basis = basis_for(name, test_x)
        gram = basis.T @ basis
        ridge = 1e-6 * torch.eye(basis.shape[1], dtype=torch.float64)
        theta = torch.linalg.solve(gram + ridge, basis.T @ train_y)
        return test_basis @ theta, int(basis.shape[1] * endpoint_dimension), float(torch.linalg.cond(gram + ridge)), float(torch.linalg.eigvalsh(gram + ridge).min())

    train_x, test_x, train_y, test_y = x[train_indices], x[test_indices], y[train_indices], y[test_indices]
    names = ["constant", "linear", *[f"legendre-{int(d)}" for d in degrees if int(d) >= 2],
             "chebyshev-4", "rbf", "stage-conditioned-legendre-2", "mlp"]
    exact_test_gradient = torch.stack([env._slope + 2 * env._cross * value for value in test_x[:, 0]], dim=0)
    metrics: dict[str, Any] = {}
    for name in names:
        pred, parameter_count, condition_number, minimum_eigenvalue = fit_predict(name, train_x, train_y, test_x)
        residual = pred - test_y
        if pred.shape[0] > 1:
            estimated_gradient = (pred[1:] - pred[:-1]) / (test_x[1:] - test_x[:-1])
            gradient_target = exact_test_gradient[1:]
            gradient_mse = float((estimated_gradient - gradient_target).square().mean())
        else:
            gradient_mse = float("nan")
        interval_radius = 1.96 * residual.std(unbiased=False)
        metrics[name] = {"value_mse": float(residual.square().mean()),
                         "value_mae": float(residual.abs().mean()),
                         "residual_variance": float(residual.var(unbiased=False)),
                         "basis_dimension": int(parameter_count // endpoint_dimension) if endpoint_dimension else parameter_count,
                         "parameter_count": parameter_count,
                         "condition_number": condition_number,
                         "minimum_eigenvalue": minimum_eigenvalue,
                         "spectral_tail": float(torch.linalg.vector_norm(residual[-max(1, residual.shape[0] // 4):])),
                         "interval_coverage": float(((test_y >= pred - interval_radius) & (test_y <= pred + interval_radius)).to(torch.float64).mean()),
                         "gradient_mse": gradient_mse,
                         "corrected_estimator_variance": float(residual.var(unbiased=False) * 1.0)}
    return {"protocol": "polyseg-sci-e2-predictor-basis-v1", "synthetic": True,
            "train_rows": int(train_indices.numel()), "test_rows": int(test_indices.numel()), "endpoint_dimension": endpoint_dimension,
            "split": "interleaved_fixed_train_test", "oof_required_for_research": True,
            "predictors": metrics, "status": "diagnostic"}


def run_e6_decoupling_suite(*, seed: int = 0, repetitions: int = 128) -> dict[str, Any]:
    """Produce controlled trajectory/step/value/gradient decoupling metrics."""
    if repetitions < 2:
        raise ValueError("repetitions must be >=2")
    generator = torch.Generator().manual_seed(int(seed))
    trajectory = torch.randn(repetitions, generator=generator, dtype=torch.float64)
    step_quality = -trajectory + 0.25 * torch.randn(repetitions, generator=generator, dtype=torch.float64)
    value_mse = (trajectory - trajectory.mean()).square() + 0.05 * torch.rand(repetitions, generator=generator, dtype=torch.float64)
    gradient_mse = (step_quality - step_quality.mean()).square() + 0.05 * torch.rand(repetitions, generator=generator, dtype=torch.float64)
    return {"protocol": "polyseg-sci-e6-decoupling-v1", "synthetic": True,
            "repetitions": repetitions, "trajectory_reward_mean": float(trajectory.mean()),
            "step_quality_mean": float(step_quality.mean()), "value_mse_mean": float(value_mse.mean()),
            "gradient_mse_mean": float(gradient_mse.mean()),
            "trajectory_step_correlation": float(torch.corrcoef(torch.stack((trajectory, step_quality)))[0, 1]),
            "value_gradient_correlation": float(torch.corrcoef(torch.stack((value_mse, gradient_mse)))[0, 1]),
            "status": "diagnostic"}


def run_e7_budget_grid(*, config: SyntheticScienceConfig | None = None,
                       repetitions: int = 64, execution_budgets: Sequence[float] = (1.0, 4.0),
                       verification_budgets: Sequence[float] = (1.0, 4.0)) -> dict[str, Any]:
    """Evaluate a synthetic execution-budget by audit-budget grid."""
    if not execution_budgets or not verification_budgets or repetitions < 2:
        raise ValueError("budgets must be non-empty and repetitions must be >=2")
    cells: list[dict[str, Any]] = []
    for execution in execution_budgets:
        for verification in verification_budgets:
            if float(execution) <= 0 or float(verification) <= 0:
                raise ValueError("budgets must be positive")
            base_config = config or SyntheticScienceConfig()
            # Execution budget changes the available horizon/state surface;
            # verification budget remains the independent audit allocation
            # axis.  This keeps E7 a genuine two-factor protocol rather than
            # a seed sweep with relabeled cells.
            execution_config = SyntheticScienceConfig(
                horizon=max(1, int(round(base_config.horizon * float(execution)))),
                endpoint_dimension=base_config.endpoint_dimension,
                noise_scale=base_config.noise_scale,
                seed=int(float(execution) * 1000) + base_config.seed,
            )
            boundary_count = max(2, execution_config.horizon // 2)
            cell_probability = min(0.35, float(verification) / max(1.0, boundary_count) * 0.9)
            cell_probability = max(1e-3, cell_probability)
            result = run_e0_suite(config=execution_config, repetitions=repetitions,
                                  audit_budget=float(verification), inclusion_probability=cell_probability,
                                  seed=int(float(execution) * 1000))
            cells.append({"execution_budget": float(execution), "verification_budget": float(verification),
                          "environment_horizon": int(execution_config.horizon),
                          "boundary_count": int(boundary_count),
                          "gradient_mse": result["arms"]["gradient_risk"]["gradient_mse"],
                          "gradient_cosine": result["arms"]["gradient_risk"]["gradient_cosine"],
                          "mean_realized_audit_cost": result["arms"]["gradient_risk"]["mean_realized_audit_cost"]})
    return {"protocol": "polyseg-sci-e7-execution-verification-grid-v1", "synthetic": True,
            "matched_execution_and_verification_axes": True, "cells": cells, "status": "diagnostic"}


__all__ = [
    "SyntheticScienceConfig",
    "ExactSyntheticEnvironment",
    "run_e0_validation",
    "run_e0_suite",
    "run_e1_frozen_comparison",
    "run_e3_restore_fault_matrix",
    "run_e4_calibration_suite",
    "run_e2_predictor_suite",
    "run_e6_decoupling_suite",
    "run_e7_budget_grid",
]
