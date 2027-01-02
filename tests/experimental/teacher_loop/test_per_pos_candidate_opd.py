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

import asyncio
import base64
import io
from contextlib import asynccontextmanager

import aiohttp
import numpy as np
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer

from verl.experimental.teacher_loop.teacher_manager import PerPositionTeacher
from verl.trainer.distillation.losses import student_topk_per_pos_reverse_kl


@asynccontextmanager
async def teacher(handler):
    app = web.Application()
    app.router.add_post("/inference/v1/generate", handler)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        yield PerPositionTeacher(session, str(server.make_url("/")), "test", max_concurrency=2)


def encode(scores):
    buf = io.BytesIO()
    np.save(buf, scores, allow_pickle=False)
    return web.json_response({"prompt_token_id_logprobs": base64.b64encode(buf.getvalue()).decode()})


@pytest.mark.asyncio
async def test_prefill_order_and_gradients():
    requests = {}
    completed = []
    second_done = asyncio.Event()
    # Synthetic next-token distributions indexed by the preceding token.
    table = torch.randn(20, 20, generator=torch.Generator().manual_seed(7)).log_softmax(-1)

    async def score(request):
        data = await request.json()
        tokens = data["token_ids"]
        requests[tokens[0]] = data
        params = data["sampling_params"]
        rows = torch.tensor(params["prompt_logprob_token_ids"])
        source = tokens[params["prompt_logprob_start"] : -1]
        scores = table[source].gather(1, rows.clamp_min(0)).masked_fill(rows == -1, -torch.inf)
        if tokens[0] == 1:
            await asyncio.wait_for(second_done.wait(), timeout=5)
        elif tokens[0] == 5:
            second_done.set()
        completed.append(tokens[0])
        return encode(scores.numpy())

    tokens = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 0], [0, 9, 10, 0, 0], [0, 1, 0, 0, 0]])
    mask = torch.tensor([[1, 0, 1], [1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    ids = torch.full((4, 3, 2), -1)
    ids[mask] = torch.tensor([[7, 2], [6, 1], [4, 5], [3, 9], [0, 8]])
    student = torch.randn(4, 3, 2).masked_fill(~mask[..., None], -torch.inf).requires_grad_()
    async with teacher(score) as client:
        loss, scores = await client.reverse_kl(tokens, tokens != 0, mask, ids, student)
    assert completed == [5, 1, 9]
    for key, sequence, start, rows in [
        (1, [1, 2, 3, 4], 0, [[7, 2], [-1, -1], [6, 1]]),
        (5, [5, 6, 7, 8], 1, [[4, 5], [3, 9]]),
        (9, [9, 10], 0, [[0, 8]]),
    ]:
        assert requests[key] == {
            "model": "test",
            "token_ids": sequence,
            "sampling_params": {
                "max_tokens": 1,
                "prompt_logprobs": 0,
                "prompt_logprob_start": start,
                "prompt_logprob_token_ids": rows,
            },
        }
    expected = torch.zeros_like(student)
    expected[mask] = table[[1, 3, 6, 7, 9]].gather(1, ids[mask])
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    torch.testing.assert_close(loss, student_topk_per_pos_reverse_kl(student, expected, mask))
    loss.sum().backward()
    assert student.grad.isfinite().all() and student.grad[mask].abs().sum() > 0
    assert not student.grad[~mask].any()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 422, 200])
async def test_unsupported_server(status):
    async def unsupported(request):
        return web.json_response({"error": "unknown parameter"}, status=status)

    async with teacher(unsupported) as client:
        with pytest.raises(RuntimeError, match="vLLM #56984"):
            await client.reverse_kl(
                torch.tensor([[1, 2]]), torch.ones(1, 2), torch.ones(1, 1), torch.tensor([[[3]]]), torch.zeros(1, 1, 1)
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scores", [np.zeros((2, 1), np.float32), np.zeros((1, 2)), np.full((1, 2), np.nan, np.float32)]
)
async def test_invalid_scores(scores):
    async def invalid(request):
        return encode(scores)

    async with teacher(invalid) as client:
        with pytest.raises(ValueError, match="scores"):
            await client.reverse_kl(
                torch.tensor([[1, 2]]),
                torch.ones(1, 2),
                torch.ones(1, 1),
                torch.tensor([[[3, 4]]]),
                torch.zeros(1, 1, 2),
            )


def test_constant_offsets():
    student = torch.tensor([[[-4.0, -2.0, -3.0], [-1.0, -9.0, -7.0]]])
    teacher_scores = student + torch.tensor([[[-11.25], [0.75]]])
    loss = student_topk_per_pos_reverse_kl(student, teacher_scores, torch.ones(1, 2))
    assert torch.equal(loss, torch.zeros_like(loss))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reverse_kl_dx(dtype):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(2, 3, 11, generator=generator, dtype=dtype, requires_grad=True)
    teacher_logits = torch.randn(2, 3, 11, generator=generator, requires_grad=True)
    mask = torch.tensor([[True, False, True], [True, True, False]])
    values, ids = logits.topk(4)
    scores = teacher_logits.gather(-1, ids).masked_fill(~mask[..., None], -torch.inf)
    actual = student_topk_per_pos_reverse_kl(values, scores, mask)
    assert actual.dtype == torch.float32
    dx = torch.autograd.grad(actual.sum(), (logits, teacher_logits), allow_unused=True)
    assert dx[1] is None
    # Reference in probability space, independently normalizing gathered full-vocab probabilities.
    p = logits.float().softmax(-1).gather(-1, ids)
    q = teacher_logits.softmax(-1).gather(-1, ids)
    p = p / p.sum(-1, keepdim=True)
    q = q / q.sum(-1, keepdim=True)
    expected = (p * (p / q).log()).sum(-1) * mask
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(dx[0], torch.autograd.grad(expected.sum(), logits)[0])
    assert not dx[0][~mask].any()


@pytest.mark.asyncio
async def test_empty_batch_and_invalid_support_skip_http():
    calls = []

    async def unexpected(request):
        calls.append(request)
        return web.Response(status=500)

    tokens = torch.tensor([[1, 2]])
    ids = torch.tensor([[[3, 3]]])
    values = torch.full((1, 1, 2), -torch.inf, requires_grad=True)
    async with teacher(unexpected) as client:
        loss, scores = await client.reverse_kl(tokens, tokens != 0, torch.zeros(1, 1), ids, values)
        assert not loss.any() and not scores.any()
        loss.sum().backward()
        assert not values.grad.any()
        with pytest.raises(ValueError, match="unique"):
            await client.reverse_kl(tokens, tokens != 0, torch.ones(1, 1), ids, values)
        with pytest.raises(ValueError, match="padding"):
            await client.reverse_kl(tokens, torch.tensor([[1, 0]]), torch.ones(1, 1), ids, values)
    assert not calls
