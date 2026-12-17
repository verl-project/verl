# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend tests/e2e/common/rlhf/weight_transfer/
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Run the same prompt batch on cold-loaded and live-updated vLLM engines."""

from contextlib import contextmanager
from pathlib import Path


class OfflineWeightSyncClient:
    """Adapt vLLM's offline LLM request envelopes to its VLLMWeightSyncClient protocol."""

    def __init__(self, llm):
        self.llm = llm

    def init_weight_transfer_engine(self, init_info):
        self.llm.init_weight_transfer_engine({"init_info": init_info})

    def start_weight_update(self):
        self.llm.start_weight_update()

    def update_weights(self, update_info):
        self.llm.update_weights({"update_info": update_info})

    def finish_weight_update(self, weight_version=None):
        self.llm.finish_weight_update(weight_version)

    def shutdown_weight_transfer_engine(self):
        self.llm.shutdown_weight_transfer_engine()


@contextmanager
def rollout(path: Path, *, backend: str | None = None, **model_kwargs):
    from vllm import LLM

    llm = LLM(
        model=str(path),
        load_format="dummy" if backend else "safetensors",
        weight_transfer_config={"backend": backend} if backend else None,
        skip_tokenizer_init=True,
        generation_config="vllm",
        tensor_parallel_size=2,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        enable_prefix_caching=False,
        enable_sleep_mode=True,
        enforce_eager=True,
        gpu_memory_utilization=0.45,
        additional_config={"weight_nz_mode": 0},
        **model_kwargs,
    )
    try:
        yield llm
    finally:
        # Release both devices before constructing the other engine.
        llm.llm_engine.engine_core.shutdown()


def signature(llm):
    from vllm import SamplingParams

    sampling = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=1, detokenize=False)
    prompts = [{"prompt_token_ids": list(range(1, n + 1))} for n in (17, 137)]
    outputs = llm.generate(prompts, sampling, use_tqdm=False)
    assert len(outputs) == len(prompts)
    result = []
    for request in outputs:
        output = request.outputs[0]
        assert output.logprobs and len(output.token_ids) == sampling.max_tokens
        result.append(tuple((t, probs[t].logprob) for t, probs in zip(output.token_ids, output.logprobs, strict=True)))
    return result
