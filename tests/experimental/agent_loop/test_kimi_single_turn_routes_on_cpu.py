# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import asyncio
import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop


@pytest.mark.parametrize("missing_row", [None, 0, 1])
def test_single_turn_validates_real_prefill_and_decode_routes(missing_row):
    """The TQ-consumed output must reject holes before it reaches transport."""
    loop = object.__new__(SingleTurnAgentLoop)
    loop.response_length = 1
    loop._kimi_full_r3 = True
    loop.rollout_config = SimpleNamespace(full_determinism=False)
    loop.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="kimi_k31",
            text_config=SimpleNamespace(
                num_hidden_layers=2,
                num_experts=4,
                num_experts_per_token=2,
                first_k_dense_replace=1,
                moe_renormalize=True,
                routed_scaling_factor=1.0,
            ),
        )
    )
    ids = np.zeros((2, 2, 2), dtype=np.int32)
    ids[:, 1] = [[0, 1], [2, 3]]
    weights = np.zeros(ids.shape, dtype=np.float32)
    weights[:, 1] = 0.5
    if missing_row is not None:
        ids[missing_row, 1] = 0
        weights[missing_row, 1] = 0
    token_output = SimpleNamespace(
        token_ids=[3],
        log_probs=[-0.1],
        num_preempted=0,
        routed_experts=ids,
        routed_expert_weights=weights,
        extra_fields={},
    )
    loop.server_manager = SimpleNamespace(generate=AsyncMock(return_value=token_output))
    loop.process_multi_modal_info = AsyncMock(return_value={})
    loop._get_mm_processor_kwargs = Mock(return_value={})
    loop._assert_mm_supported = Mock()
    loop.ct_build_initial_tokens = AsyncMock(return_value=[1, 2])
    loop.ct_merge_assistant_token = AsyncMock(
        return_value=(
            SimpleNamespace(token_ids=[1, 2, 3]),
            [1],
            [-0.1],
        )
    )
    run = inspect.unwrap(SingleTurnAgentLoop.run)
    if missing_row is not None:
        with pytest.raises(ValueError, match="duplicate top-k expert IDs"):
            asyncio.run(run(loop, {}, raw_prompt=[]))
    else:
        output = asyncio.run(run(loop, {}, raw_prompt=[]))
        np.testing.assert_array_equal(output.routed_experts, ids)
        np.testing.assert_array_equal(output.routed_expert_weights, weights)
