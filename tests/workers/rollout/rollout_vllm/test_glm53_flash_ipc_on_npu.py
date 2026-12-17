# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend tests/e2e/common/rlhf/weight_transfer/{npu_ipc,reference_check}.py
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""GLM-5.3-Flash TP2 rollout reload through verl's colocated NPU IPC path.

Requires two IPC-capable NPUs, vLLM-Ascend with Glm5NextForCausalLM, Transformers
5.19 and ~5 GB of temporary disk. No downloaded weights, tokenizer or Ray cluster.

ASCEND_RT_VISIBLE_DEVICES=0,1 pytest -s tests/workers/rollout/rollout_vllm/test_glm53_flash_ipc_on_npu.py
"""

import asyncio
import math
import multiprocessing
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from tests.workers.rollout.rollout_vllm.glm53_flash_weights import (
    checkpoint_shapes,
    flash_config,
    iter_weights,
    write_checkpoint,
)

TP = 2


@contextmanager
def _rollout(path: Path, load_format: str):
    from vllm import LLM

    llm = LLM(
        model=str(path),
        load_format=load_format,
        skip_tokenizer_init=True,
        generation_config="vllm",
        tensor_parallel_size=TP,
        dtype="bfloat16",
        max_model_len=1024,
        block_size=128,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        enable_prefix_caching=False,
        enable_sleep_mode=True,
        enforce_eager=True,
        gpu_memory_utilization=0.45,
        additional_config={"weight_nz_mode": 0},
        worker_extension_cls="verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension",
    )
    try:
        yield llm
    finally:
        # Release both devices before constructing the other engine.
        llm.llm_engine.engine_core.shutdown()


def _signature(llm):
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


def _send(rank: int, handle: str, path: Path):
    import torch_npu  # noqa: F401 - register NPU tensor reductions before importing the sender

    from verl.workers.rollout.vllm.utils.bucketed_weight_transfer import BucketedWeightSender

    torch.npu.set_device(rank)
    # The two embedding-sized weights exceed the bucket and exercise direct IPC too.
    sender = BucketedWeightSender(handle, bucket_size_mb=512, use_shm=False)
    asyncio.run(sender.async_send_weights(iter_weights(path, torch.device("npu", rank))))


def _reload(llm, path: Path):
    handles = llm.collective_rpc("_get_zmq_handle")
    assert len(handles) == len(set(handles)) == TP
    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])
    ctx = multiprocessing.get_context("spawn")
    senders = []
    try:
        for rank, handle in enumerate(handles):
            process = ctx.Process(target=_send, args=(rank, handle, path))
            process.start()
            senders.append(process)
        llm.collective_rpc("update_weights_from_ipc", kwargs={"use_shm": False}, timeout=300)
        for rank, process in enumerate(senders):
            process.join(timeout=60)
            assert process.exitcode == 0, f"IPC sender {rank} failed or hung: {process.exitcode=}"
    finally:
        for process in senders:
            if process.is_alive():
                process.kill()
            process.join()
    llm.wake_up(tags=["kv_cache"])


def test_glm53_flash_ipc(tmp_path, monkeypatch):
    pytest.importorskip("torch_npu")
    if torch.npu.device_count() < TP:
        pytest.skip("GLM-5.3-Flash TP2 requires two NPUs")

    from verl.utils.distributed.device import is_support_ipc

    if not is_support_ipc():
        pytest.skip("This test requires device IPC support")

    monkeypatch.setenv("VERL_RAY_JOB_ID", uuid.uuid4().hex)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    config = flash_config()
    config.save_pretrained(tmp_path)
    write_checkpoint(tmp_path, checkpoint_shapes(config))

    with _rollout(tmp_path, "safetensors") as reference:
        expected = _signature(reference)
        assert all(math.isfinite(logprob) for seq in expected for _, logprob in seq)

    with _rollout(tmp_path, "dummy") as rollout:
        assert _signature(rollout) != expected, "The prompts cannot distinguish dummy from checkpoint weights"
        for step in (1, 2):
            _reload(rollout, tmp_path)
            assert _signature(rollout) == expected, f"IPC update {step} differs from cold loading"
