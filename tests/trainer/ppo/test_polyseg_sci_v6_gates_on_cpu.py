"""Focused tests for the v6 research-eligibility gates."""

import torch
import pytest

from polyseg_sci import (
    CausalSegmenter,
    FeatureMapContract,
    FidelitySpec,
    EndpointSchema,
    EndpointSpec,
    ExactSyntheticEnvironment,
    SyntheticScienceConfig,
    run_e0_validation,
    run_e0_suite,
    run_e1_frozen_comparison,
    run_e3_restore_fault_matrix,
    run_e2_predictor_suite,
    run_e4_calibration_suite,
    run_e6_decoupling_suite,
    run_e7_budget_grid,
    BudgetLedger,
)
from verl.trainer.ppo.polyseg_sci_provider import ScienceRoundResponse


def _schema():
    hf = FidelitySpec("score-hf", "HF", "gold", "v1", 1.0, kind="gold")
    return EndpointSchema((EndpointSpec("score", "score", "u", hf_fidelity_id="score-hf", fidelities=(hf,)),), weights=(1.0,))


def test_feature_and_event_provenance_are_serialized():
    fmap = FeatureMapContract.fit([[0.0], [1.0]], ["progress"], split_ids=["train-a", "train-b"])
    assert fmap.training_split_hash
    restored = FeatureMapContract.from_dict(fmap.to_dict())
    assert restored.fingerprint == fmap.fingerprint
    boundaries = CausalSegmenter(rule="event", m=2).segment(
        [True, True, True, True], event_positions=[2, 4],
        event_ids=["tool-1", "tool-2"], event_timestamps=[1.0, 2.0],
        event_state_hashes=["state-a", "state-b"],
    )
    assert boundaries[0].trigger_event_id == "tool-1"
    assert boundaries[0].boundary_state_hash == "state-a"


def test_e0_simulator_reports_ipw_diagnostics():
    result = run_e0_validation(config=SyntheticScienceConfig(seed=4), repetitions=128)
    assert result["status"] in {"passed", "diagnostic"}
    assert result["covariance_error_frobenius"] >= 0
    assert len(result["empirical_covariance"]) == 2
    assert result["gradient_covariance_error_frobenius"] >= 0
    assert len(result["truth_gradient"]) == 2


def test_exact_environment_rejects_misaligned_gradient_inputs():
    env = ExactSyntheticEnvironment()
    with pytest.raises(ValueError):
        env.exact_gradient(torch.ones(2, 3), [0.0, 1.0])


def test_e0_e1_suite_reports_matched_budget_gradient_diagnostics():
    result = run_e0_suite(repetitions=32, branch_counts=(1, 2))
    assert result["status"] == "passed"
    assert set(result["arms"]) == {"uniform", "gradient_risk"}
    assert result["arms"]["uniform"]["min_inclusion_probability"] > 0
    assert result["arms"]["gradient_risk"]["gradient_covariance_trace"] >= 0
    comparison = run_e1_frozen_comparison(repetitions=16, branch_counts=(1,))
    assert comparison["matched_budget"] is True
    assert comparison["same_trajectory_across_arms"] is True
    assert comparison["focus_reproduction_status"] == "external_harness_required"
    assert "mse_risk" in comparison["arms"]


def test_ledger_restore_replays_the_event_journal():
    ledger = BudgetLedger(5.0)
    ledger.reserve("query", 2.0, reference="q0")
    ledger.commit("query", 1.5, planned=2.0, reference="q0")
    payload = ledger.to_dict()
    payload["consumed"]["query"] = 0.5
    payload["spent"] = 0.5
    payload["remaining"] = 4.0
    with pytest.raises(ValueError, match="event journal"):
        BudgetLedger.from_state_dict(payload)


def test_synthetic_e3_e4_e6_e7_diagnostics_are_explicitly_labeled():
    e2 = run_e2_predictor_suite(rows=16, endpoint_dimension=2, degrees=(2, 4))
    assert e2["synthetic"] is True
    assert "legendre-2" in e2["predictors"]
    e3 = run_e3_restore_fault_matrix()
    assert e3["synthetic"] is True
    assert e3["live_openai4s_evidence"] is False
    assert e3["false_valid_rate"] == 0.0
    e4 = run_e4_calibration_suite(rows=16, endpoint_dimension=2)
    assert e4["synthetic"] is True
    assert e4["endpoint_dimension"] == 2
    assert e4["heldout_row_count"] > 0
    assert e4["domain_shift_available"] is True
    e6 = run_e6_decoupling_suite(repetitions=8)
    assert e6["synthetic"] is True
    e7 = run_e7_budget_grid(repetitions=8, execution_budgets=(1.0,), verification_budgets=(1.0,))
    assert e7["synthetic"] is True
    assert len(e7["cells"]) == 1
    assert e7["cells"][0]["environment_horizon"] >= 1


def test_transport_preserves_explicit_missing_endpoint_cells():
    response = ScienceRoundResponse(
        fields={
            "segment_ids": [-1, -1],
            "segment_mask": [False],
            "science_boundary_values": [[1.0, float("nan")], [2.0, float("nan")]],
            "science_boundary_mask": [False],
            "science_endpoint_mask": [[True, False], [True, False]],
        },
        audit={"correction": {"unbiased_under_response_model": False}},
    )
    assert response.fields["science_endpoint_mask"][0][1] is False
