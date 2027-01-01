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

import math
import random

import pytest

from verl.workers.rollout.tail_speculation import (
    AcceptanceCircuitBreaker,
    GRPOSiblingCorpusManager,
    IdleReplicaSpreadPolicy,
    PromptGroupCorpus,
    SiblingCorpusConfig,
    TailGateConfig,
    TailSpeculationGate,
    extract_speculative_method,
    resolve_speculative_sleep_level,
)


@pytest.mark.parametrize(
    ("spec_cfg", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ({}, None),
        ({"method": None, "model": None}, None),
        ({"method": "suffix", "suffix_decoding_max_tree_depth": 24}, "suffix"),
        ({"method": "  NGRAM  "}, "ngram"),
        ({"method": "none"}, "none"),
        ({"method": "eagle3", "model": "yuhuili/EAGLE3"}, "eagle3"),
        ('{"method": "suffix"}', "suffix"),
        ('{"method": "eagle3", "num_speculative_tokens": 3}', "eagle3"),
        ("null", None),
        ("{}", None),
        ({"model": "draft-model-ckpt", "num_speculative_tokens": 4}, "draft_model"),
        ({"num_speculative_tokens": 3}, "unknown"),
        ("not-valid-json", "unknown"),
        ("[1, 2, 3]", "unknown"),
        ({"method": 123}, "unknown"),
    ],
)
def test_extract_speculative_method(spec_cfg, expected):
    assert extract_speculative_method(spec_cfg) == expected


@pytest.mark.parametrize(
    ("kwargs", "expected_level"),
    [
        ({}, 2),
        ({"speculative_config": {"method": "suffix"}}, 2),
        ({"speculative_config": '{"method": "ngram", "num_speculative_tokens": 3}'}, 2),
        ({"speculative_config": {"method": "none"}}, 2),
        ({"speculative_config": {"method": "eagle3", "model": "draft"}}, 1),
        ({"speculative_config": '{"method": "mtp", "num_speculative_tokens": 2}'}, 1),
        ({"speculative_config": {"model": "draft-ckpt"}}, 1),
        ({"speculative_config": "invalid-json"}, 1),
        ({"mtp_rollout_enabled": True, "speculative_config": {"method": "suffix"}}, 1),
        ({"sparse_update": True, "speculative_config": {"method": "suffix"}}, 1),
        ({"speculative_config": {"method": "suffix"}, "lora_as_adapter": True, "lora_resync_base": False}, 1),
        ({"speculative_config": {"method": "suffix"}, "lora_as_adapter": True, "lora_resync_base": True}, 2),
        ({"speculative_config": {"method": "eagle3"}, "lora_as_adapter": True, "lora_resync_base": True}, 1),
    ],
)
def test_resolve_speculative_sleep_level(kwargs, expected_level):
    assert resolve_speculative_sleep_level(**kwargs) == expected_level


def test_tail_gate_config_validation():
    with pytest.raises(TypeError):
        TailGateConfig(tail_batch_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TailGateConfig(graph_buckets=(4, 2, 8))
    with pytest.raises(ValueError):
        TailGateConfig(tail_batch_threshold=16, graph_buckets=(1, 2, 4, 8))
    with pytest.raises(ValueError):
        TailGateConfig(min_accept_rate=math.nan)
    with pytest.raises(ValueError):
        TailGateConfig(min_spread_roi=1.0)
    # Mutable list input is normalized to an immutable tuple.
    cfg = TailGateConfig(graph_buckets=[1, 2, 4, 8])  # type: ignore[arg-type]
    assert cfg.graph_buckets == (1, 2, 4, 8) and isinstance(cfg.graph_buckets, tuple)


def test_tail_speculation_gate_bulk_bypass_and_bucket_alignment():
    gate = TailSpeculationGate(TailGateConfig(tail_batch_threshold=8, max_spec_tokens=7, graph_buckets=(1, 2, 4, 8)))

    with pytest.raises(ValueError):
        gate.plan_step(-1)
    empty = gate.plan_step(0)
    assert not empty.active and empty.k_eff == 0 and empty.reason == "empty_batch"

    for bulk_b in (9, 16, 64):
        dec = gate.plan_step(bulk_b)
        assert not dec.active and dec.k_eff == 0 and dec.graph_bucket is None
        assert dec.reason == "bulk_phase_bypass"

    expected = {
        1: (True, 7, 8, 8),
        2: (True, 3, 8, 8),
        3: (True, 1, 6, 8),
        4: (True, 1, 8, 8),
        5: (False, 0, 5, 8),
        8: (False, 0, 8, 8),
    }
    for b_run, (exp_active, exp_k, exp_verify, exp_bucket) in expected.items():
        dec = gate.plan_step(b_run)
        assert (dec.active, dec.k_eff, dec.verify_tokens, dec.graph_bucket) == (
            exp_active,
            exp_k,
            exp_verify,
            exp_bucket,
        )


def test_circuit_breaker_single_probe_and_k0_preserves_cooldown():
    gate = TailSpeculationGate(
        TailGateConfig(
            tail_batch_threshold=8,
            max_spec_tokens=7,
            graph_buckets=(1, 2, 4, 8),
            min_accept_rate=0.5,
            breaker_min_proposed=4,
            breaker_cooldown_steps=2,
        )
    )
    gate.observe_verification(proposed=4, accepted=1)
    assert gate.breaker.state == "open"
    assert gate.breaker.trip_count == 1

    # K=0 tail steps (B=5..8) must not burn cooldown.
    for _ in range(5):
        dec = gate.plan_step(6)
        assert not dec.active and dec.reason == "tail_ar_bucket_full"
    assert gate.breaker.state == "open"

    # Two eligible tail steps exhaust cooldown.
    assert gate.plan_step(1).reason == "circuit_breaker_open"
    assert gate.plan_step(1).reason == "circuit_breaker_open"

    # Next eligible step enters single-probe half_open with a unique probe_id.
    probe = gate.plan_step(1)
    assert probe.active and probe.reason == "tail_spec_probe" and probe.probe_id is not None
    assert gate.breaker.state == "half_open" and gate.breaker.probe_in_flight

    # Stale pre-trip untagged (probe_id=None) and mismatched-ID observations must NOT release/settle probe.
    gate.observe_verification(proposed=0, accepted=0)
    gate.observe_verification(proposed=4, accepted=4)
    gate.observe_verification(proposed=0, accepted=0, probe_id=0)
    gate.observe_verification(proposed=4, accepted=4, probe_id=0)
    assert gate.breaker.state == "half_open" and gate.breaker.probe_in_flight

    # Second concurrent step while probe is in flight remains blocked.
    concurrent = gate.plan_step(1)
    assert not concurrent.active and concurrent.reason == "circuit_breaker_open"

    # Empty-draft observation for the active probe releases probe without tripping.
    gate.observe_verification(proposed=0, accepted=0, probe_id=probe.probe_id)
    assert gate.breaker.state == "half_open" and not gate.breaker.probe_in_flight

    # Delayed observation while no probe is in flight is ignored.
    gate.observe_verification(proposed=4, accepted=0)
    assert gate.breaker.state == "half_open"

    # Re-issue probe and succeed with matching probe_id -> breaker closes.
    probe2 = gate.plan_step(1)
    assert probe2.active and probe2.probe_id is not None and probe2.probe_id != probe.probe_id
    gate.observe_verification(proposed=4, accepted=3, probe_id=probe2.probe_id)
    assert gate.breaker.state == "closed"


def test_acceptance_circuit_breaker_validation_and_reset():
    breaker = AcceptanceCircuitBreaker(min_accept_rate=0.5, min_proposed=2, cooldown_steps=1)
    with pytest.raises(ValueError):
        breaker.observe(proposed=2, accepted=3)
    breaker.observe(proposed=2, accepted=0)
    assert breaker.state == "open"
    breaker.reset()
    assert breaker.state == "closed" and breaker.rolling_accept_rate is None


def test_sibling_corpus_longest_match_tiebreak_separator_and_dedup():
    mgr = GRPOSiblingCorpusManager(
        SiblingCorpusConfig(max_depth=6, min_match_len=2, corpus_capacity_tokens=64, max_active_uids=2)
    )
    assert mgr.ingest_completed_sibling("p1", [10, 20, 30, 40, 50, 60], rollout_id="r0") == 6
    # Duplicate rollout_id is idempotent.
    assert mgr.ingest_completed_sibling("p1", [10, 20, 30, 40, 50, 60], rollout_id="r0") == 0
    assert mgr.ingest_completed_sibling("p1", [70, 80, 90], rollout_id="r1") == 3

    # Rejects negative/bool token IDs BEFORE mutating LRU UIDs.
    with pytest.raises(ValueError):
        mgr.ingest_completed_sibling("bad_uid", [1, -1, 2])
    with pytest.raises(ValueError):
        mgr.ingest_completed_sibling("bad_uid_2", [True, 2])
    assert "bad_uid" not in mgr.active_prompt_uids() and "bad_uid_2" not in mgr.active_prompt_uids()

    # Cross-boundary suffix [50, 60] ends at rollout boundary -> must not bleed into [70, 80].
    boundary_res = mgr.propose_for_request("p1", [50, 60], k_eff=3)
    assert boundary_res.num_valid == 0 and boundary_res.source == "none"

    # Sibling match (len 3) beats shorter local match (len 2).
    res = mgr.propose_for_request("p1", [20, 30, 99, 10, 20, 30], k_eff=3)
    assert res.source == "sibling" and res.match_len == 3 and res.draft_tokens == [40, 50, 60]

    # Equal match length (len 2) breaks tie in favor of local history.
    tie_res = mgr.propose_for_request("p1", [10, 20, 999, 10, 20], k_eff=2)
    assert tie_res.source == "local" and tie_res.match_len == 2 and tie_res.draft_tokens[:1] == [999]

    # LRU UID eviction refreshes recency on read (propose/export) and supports explicit release.
    mgr.ingest_completed_sibling("p2", [1, 2, 3, 4])
    # Accessing p1 makes p1 MRU so inserting p3 evicts p2 rather than p1.
    assert mgr.propose_for_request("p1", [10, 20, 30], k_eff=2).source == "sibling"
    mgr.ingest_completed_sibling("p3", [5, 6, 7, 8])
    assert mgr.active_prompt_uids() == ["p1", "p3"]
    # Exporting p1 also refreshes recency so inserting p4 evicts p3 rather than p1.
    assert mgr.export_corpus_ring("p1")[1] > 0
    mgr.ingest_completed_sibling("p4", [9, 10, 11, 12])
    assert mgr.active_prompt_uids() == ["p1", "p4"]
    assert mgr.release_prompt_uid("p4") is True
    assert mgr.release_prompt_uid("p4") is False


def test_prompt_group_corpus_ring_wrap_matches_bruteforce_reference():
    rng = random.Random(2026)
    corpus = PromptGroupCorpus(max_depth=4, capacity_tokens=24)

    def _brute_force(tokens, history, *, max_depth, min_match_len, k_eff):
        n = len(tokens)
        max_d = min(max_depth, len(history))
        for depth in range(max_d, min_match_len - 1, -1):
            suffix = list(history[-depth:])
            for end in range(n - 1, depth - 1, -1):
                if tokens[end] == -1:
                    continue
                window = tokens[end - depth : end]
                if -1 in window or window != suffix:
                    continue
                cont = []
                for pos in range(end, min(n, end + k_eff)):
                    if tokens[pos] == -1:
                        break
                    cont.append(tokens[pos])
                if cont:
                    return depth, cont
        return 0, []

    for step in range(40):
        seq = [rng.randint(0, 4) for _ in range(rng.randint(3, 10))]
        corpus.ingest(seq, rollout_id=f"r{step}")
        query = [rng.randint(0, 4) for _ in range(rng.randint(2, 6))]
        got = corpus.lookup(query, min_match_len=2, k_eff=3)
        ref = _brute_force(corpus._tokens, query, max_depth=4, min_match_len=2, k_eff=3)
        assert got == ref


def test_confidence_gating_and_spread_policy():
    mgr = GRPOSiblingCorpusManager(SiblingCorpusConfig(max_depth=4, min_match_len=2, min_confidence=0.6))
    mgr.ingest_completed_sibling("p1", [1, 2, 3, 4])
    # Initial Laplace confidence (0+1)/(0+2) = 0.5 < 0.6 -> suppressed.
    suppressed = mgr.propose_for_request("p1", [1, 2], k_eff=2)
    assert suppressed.num_valid == 0 and suppressed.source == "none"

    mgr.observe_verification(match_len=2, proposed=4, accepted=4)
    allowed = mgr.propose_for_request("p1", [1, 2], k_eff=2)
    assert allowed.source == "sibling" and allowed.draft_tokens == [3, 4] and allowed.confidence > 0.6

    policy = IdleReplicaSpreadPolicy(TailGateConfig())
    dec_no_idle = policy.evaluate(
        local_running=2,
        peer_running_counts=[1, 2],
        prefix_len=8192,
        estimated_remaining_tokens=4096,
    )
    assert not dec_no_idle.should_spread and dec_no_idle.reason == "no_idle_peer"

    dec_spread = policy.evaluate(
        local_running=2,
        peer_running_counts=[1, 0, 3],
        prefix_len=8192,
        estimated_remaining_tokens=4096,
        kv_pool_hit=True,
    )
    assert dec_spread.should_spread and dec_spread.target_replica_id == 1
    assert dec_spread.roi_ratio >= 3.0
