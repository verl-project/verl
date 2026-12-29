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
"""CPU-only tests for the analytical auto-parallel memory model.

These pin the two formula corrections that changed which parallelism configuration the search
picks, so a regression in either shows up as a failing assertion rather than an OOM on a cluster.
"""

import pytest

from verl.utils.auto_parallelization import (
    _GRAD_BUFFER_BYTES_PER_PARAM,
    _OPTIMIZER_STATE_BYTES_PER_PARAM,
    _estimate_kv_cache_gb,
    _estimate_training_memory_gb,
    _iter_divisors,
    validate_degrees,
)
from verl.utils.placement import ParallelismDegrees

GIB = 1024**3


def _estimator(**overrides):
    """Qwen2.5-7B-Instruct shaped defaults: 28 query heads, 4 KV heads."""
    base = {
        "hidden_size": 3584,
        "num_layers": 28,
        "num_heads": 28,
        "num_kv_heads": 4,
        "head_dim": 128,
        "intermediate_size": 18944,
        "moe_intermediate_size": 18944,
        "vocab_size": 152064,
        "num_experts": 1,
        "dtype_bytes": 2,
        "kv_seq_len": 4096,
        "train_seq_len": 4096,
        "max_num_seqs": 16,
        "micro_batch_per_gpu": 1,
        "use_distributed_optimizer": True,
    }
    base.update(overrides)
    return base


class TestKvCacheGroupedQueryAttention:
    def test_kv_cache_scales_with_kv_heads_not_query_heads(self):
        """Regression: the estimate used 2*hidden_size, i.e. it assumed multi-head attention.

        For Qwen2.5-7B that overstated the KV cache by 28/4 = 7x and made the memory gate reject
        configurations that fit.
        """
        degrees = ParallelismDegrees(tensor_model_parallel_size=2)
        gqa = _estimate_kv_cache_gb(degrees=degrees, estimator=_estimator(), dtype_bytes=2)
        as_mha = _estimate_kv_cache_gb(degrees=degrees, estimator=_estimator(num_kv_heads=28), dtype_bytes=2)
        assert as_mha / gqa == pytest.approx(28 / 4)

    def test_matches_closed_form(self):
        est = _estimator()
        degrees = ParallelismDegrees(tensor_model_parallel_size=2)
        expected = (
            est["num_layers"]
            * est["kv_seq_len"]
            * est["max_num_seqs"]
            * 2
            * est["num_kv_heads"]
            * est["head_dim"]
            * est["dtype_bytes"]
            / 2  # TP=2, and 2 <= num_kv_heads so it shards cleanly
        ) / GIB
        assert _estimate_kv_cache_gb(degrees=degrees, estimator=est, dtype_bytes=2) == pytest.approx(expected)

    def test_tp_sharding_saturates_at_kv_head_count(self):
        """A KV head cannot be split, so TP beyond num_kv_heads replicates rather than shards."""
        est = _estimator(num_kv_heads=4)
        at_4 = _estimate_kv_cache_gb(
            degrees=ParallelismDegrees(tensor_model_parallel_size=4), estimator=est, dtype_bytes=2
        )
        at_8 = _estimate_kv_cache_gb(
            degrees=ParallelismDegrees(tensor_model_parallel_size=8), estimator=est, dtype_bytes=2
        )
        assert at_8 == pytest.approx(at_4)

    def test_explicit_head_dim_is_used(self):
        """head_dim is not always hidden_size / num_heads on newer models."""
        degrees = ParallelismDegrees(tensor_model_parallel_size=1)
        default_ratio = _estimate_kv_cache_gb(degrees=degrees, estimator=_estimator(head_dim=3584 // 28), dtype_bytes=2)
        doubled = _estimate_kv_cache_gb(degrees=degrees, estimator=_estimator(head_dim=256), dtype_bytes=2)
        assert doubled == pytest.approx(default_ratio * 2)

    def test_absent_kv_head_count_falls_back_to_multi_head(self):
        est = _estimator()
        est.pop("num_kv_heads")
        est.pop("head_dim")
        degrees = ParallelismDegrees(tensor_model_parallel_size=1)
        mha = _estimate_kv_cache_gb(
            degrees=degrees, estimator=_estimator(num_kv_heads=28, head_dim=3584 // 28), dtype_bytes=2
        )
        assert _estimate_kv_cache_gb(degrees=degrees, estimator=est, dtype_bytes=2) == pytest.approx(mha)


class TestTrainingMemoryOptimizerState:
    @staticmethod
    def _params_per_rank(est, degrees):
        """Parameter count the estimator should be costing, derived independently here."""
        hs, layers = est["hidden_size"], est["num_layers"]
        embed = 2 * est["vocab_size"] * hs
        per_layer = 4 * hs * hs + 3 * hs * est["intermediate_size"]
        tp = degrees.tensor_model_parallel_size
        pp = degrees.pipeline_model_parallel_size
        # Embeddings are vocab-parallel over TP but live on the end stages, so no PP division.
        return embed / tp + (layers * per_layer) / (tp * pp)

    def test_bytes_per_param_with_distributed_optimizer(self):
        """Regression: cost was 4x the weight bytes, which assumed bf16 optimizer state."""
        est = _estimator()
        degrees = ParallelismDegrees(tensor_model_parallel_size=8, data_parallel_size=4)
        params = self._params_per_rank(est, degrees)

        expected_bytes = est["dtype_bytes"] + _GRAD_BUFFER_BYTES_PER_PARAM + _OPTIMIZER_STATE_BYTES_PER_PARAM / 4
        got = _estimate_training_memory_gb(degrees=degrees, estimator=est)
        # Subtract the activation term, which this test is not pinning.
        activations = (
            est["num_layers"]
            * est["micro_batch_per_gpu"]
            * est["train_seq_len"]
            * est["hidden_size"]
            * est["dtype_bytes"]
            * 2.0
        ) / (GIB * 8)
        assert got - activations == pytest.approx(params * expected_bytes / GIB, rel=1e-6)

    def test_plain_adam_costs_more_than_distributed(self):
        degrees = ParallelismDegrees(tensor_model_parallel_size=2, data_parallel_size=4)
        sharded = _estimate_training_memory_gb(degrees=degrees, estimator=_estimator())
        unsharded = _estimate_training_memory_gb(degrees=degrees, estimator=_estimator(use_distributed_optimizer=False))
        assert unsharded > sharded

    def test_identical_when_dp_is_one(self):
        """With DP=1 there is nothing to shard, so both settings must agree."""
        degrees = ParallelismDegrees(tensor_model_parallel_size=8, data_parallel_size=1)
        sharded = _estimate_training_memory_gb(degrees=degrees, estimator=_estimator())
        unsharded = _estimate_training_memory_gb(degrees=degrees, estimator=_estimator(use_distributed_optimizer=False))
        assert sharded == pytest.approx(unsharded)

    def test_more_sharding_lowers_per_rank_memory(self):
        est = _estimator()
        mem = [
            _estimate_training_memory_gb(
                degrees=ParallelismDegrees(tensor_model_parallel_size=tp, data_parallel_size=1), estimator=est
            )
            for tp in (1, 2, 4, 8)
        ]
        assert mem == sorted(mem, reverse=True)

    def test_embedding_cost_is_independent_of_pipeline_depth(self):
        """Regression: embeddings were divided by PP, understating the stages that hold them."""
        small_vocab = _estimator(vocab_size=1000)
        big_vocab = _estimator(vocab_size=201000)

        def delta(pp):
            degrees = ParallelismDegrees(tensor_model_parallel_size=2, pipeline_model_parallel_size=pp)
            return _estimate_training_memory_gb(degrees=degrees, estimator=big_vocab) - _estimate_training_memory_gb(
                degrees=degrees, estimator=small_vocab
            )

        assert delta(1) == pytest.approx(delta(2))
        assert delta(1) > 0

    def test_moe_experts_shard_over_expert_parallel(self):
        moe = _estimator(num_experts=8, moe_intermediate_size=2048)
        ep1 = _estimate_training_memory_gb(
            degrees=ParallelismDegrees(tensor_model_parallel_size=2, data_parallel_size=4), estimator=moe
        )
        ep4 = _estimate_training_memory_gb(
            degrees=ParallelismDegrees(
                tensor_model_parallel_size=2, data_parallel_size=4, expert_model_parallel_size=4
            ),
            estimator=moe,
        )
        assert ep4 < ep1


class TestDivisors:
    def test_divisors_of_eight(self):
        assert sorted(_iter_divisors(8)) == [1, 2, 4, 8]

    def test_divisors_of_prime(self):
        assert sorted(_iter_divisors(7)) == [1, 7]

    @pytest.mark.parametrize("n", [0, -4])
    def test_non_positive_yields_nothing(self, n):
        assert list(_iter_divisors(n)) == []


class TestValidateDegrees:
    def test_accepts_consistent_degrees(self):
        degrees = ParallelismDegrees(tensor_model_parallel_size=2, pipeline_model_parallel_size=2)
        validate_degrees(degrees, n_gpus=16, n_gpus_per_node=8, nnodes=2)

    def test_rejects_indivisible_world_size(self):
        degrees = ParallelismDegrees(tensor_model_parallel_size=3)
        with pytest.raises(ValueError):
            validate_degrees(degrees, n_gpus=8, n_gpus_per_node=8, nnodes=1)
