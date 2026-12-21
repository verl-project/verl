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

"""Worker adapters publish role-local constraints without changing engine APIs."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from verl.workers.utils.batch_plan import get_batch_plan_spec


@pytest.mark.parametrize(
    "strategy,parallel_key",
    [
        ("fsdp", "ulysses_sequence_parallel_size"),
        ("fsdp2", "ulysses_sequence_parallel_size"),
        ("fsdp_turbo", "ulysses_sequence_parallel_size"),
        ("veomni", "ulysses_parallel_size"),
        ("torchtitan", "tensor_parallel_size"),
    ],
)
def test_worker_budget_matches_shared_splitter(strategy, parallel_key, monkeypatch):
    monkeypatch.setitem(sys.modules, "verl.workers.engine.megatron.models.util", None)
    config = SimpleNamespace(
        strategy=strategy,
        use_dynamic_bsz=True,
        max_token_len_per_gpu=32,
        micro_batch_size_per_gpu=2,
        **{parallel_key: 4},
    )
    spec, reason = get_batch_plan_spec(None, config)
    assert reason is None
    assert spec.max_token_len == 128
    assert spec.sequence_length_alignment == spec.batch_length_alignment == 1


@pytest.mark.parametrize("contiguous", [False, True])
def test_megatron_cp_vpp_and_padding_constraints(contiguous, monkeypatch):
    alignment = Mock(return_value=(8 if contiguous else 16, 128))
    monkeypatch.setitem(
        sys.modules, "verl.workers.engine.megatron.models.util", SimpleNamespace(get_thd_padding_alignment=alignment)
    )
    engine = SimpleNamespace(
        tf_config=SimpleNamespace(
            fp8=None,
            fp4=None,
            microbatch_group_size_per_vp_stage=4,
            experimental_attention_variant="dsv4_hybrid" if contiguous else None,
        )
    )
    config = SimpleNamespace(
        strategy="megatron",
        use_dynamic_bsz=True,
        max_token_len_per_gpu=1024,
        dynamic_context_parallel=False,
        context_parallel_size=2,
        tensor_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        use_remove_padding=True,
        pad_to_length=True,
        pad_to_length_bucket=128,
        use_fused_kernels=False,
    )
    spec, reason = get_batch_plan_spec(engine, config)
    assert reason is None
    assert spec.max_token_len == 2048
    assert spec.num_batches_divided_by == 4
    assert spec.sequence_length_alignment == (8 if contiguous else 16)
    assert spec.batch_length_alignment == 128
    alignment.assert_called_once_with(
        tp_size=4, cp_size=2, pad_to_length_bucket=128, cp_layout="contiguous" if contiguous else "zigzag"
    )


@pytest.mark.parametrize("precision", [{"fp8": "hybrid"}, {"fp4": "e2m1"}])
def test_dcp_and_dynamic_quantized_megatron_keep_legacy_scheduler(precision):
    config = SimpleNamespace(strategy="megatron", dynamic_context_parallel=True, use_dynamic_bsz=True)
    spec, reason = get_batch_plan_spec(None, config)
    assert spec is None and "DCP" in reason
    config.dynamic_context_parallel = False
    engine = SimpleNamespace(tf_config=SimpleNamespace(**precision))
    spec, reason = get_batch_plan_spec(engine, config)
    assert spec is None and "low-precision" in reason


def test_forward_only_budget_uses_inference_constraints_without_changing_config():
    config = SimpleNamespace(
        strategy="fsdp",
        use_dynamic_bsz=True,
        max_token_len_per_gpu=32,
        infer_max_token_len_per_gpu=64,
        micro_batch_size_per_gpu=2,
        infer_micro_batch_size_per_gpu=4,
        ulysses_sequence_parallel_size=2,
    )
    spec, reason = get_batch_plan_spec(None, config, forward_only=True)
    assert reason is None and spec.max_token_len == 128
    assert config.max_token_len_per_gpu == 32 and config.micro_batch_size_per_gpu == 2
