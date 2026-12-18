# Copyright 2026 Individual Contributor: wucong25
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

"""Exercise the native sparse sender, HCCL broadcasts, and checkpoint loader."""

import os
import socket
from multiprocessing import get_context
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config import WeightTransferConfig
from vllm.distributed.weight_transfer import WeightTransferEngineFactory, WeightTransferTrainerFactory
from vllm.plugins import load_general_plugins
from vllm_ascend.distributed.weight_transfer.sparse_hccl_engine import (
    SparseHCCLTrainerInitInfo,
    SparseWeightPatch,
)
from vllm_ascend.ops.fused_moe.routed_experts import (
    AscendRoutedExperts,
    AscendUnquantizedFusedMoEMethod,
)


class Model(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(8, dtype=torch.int32, device=device).to(torch.bfloat16),
            requires_grad=False,
        )

        self.experts = object.__new__(AscendRoutedExperts)
        torch.nn.Module.__init__(self.experts)
        self.experts.quant_method = object.__new__(AscendUnquantizedFusedMoEMethod)
        torch.nn.Module.__init__(self.experts.quant_method)
        self.experts.dynamic_eplb = False
        self.experts.moe_config = SimpleNamespace(is_act_and_mul=True)
        self.experts.w13_weight = torch.nn.Parameter(
            torch.zeros((1, 4, 6), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.experts.w2_weight = torch.nn.Parameter(
            torch.zeros((1, 3, 4), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.expert_ptr = self.experts.w13_weight.data_ptr()

    def load_weights(self, weights):
        loaded = set()
        for name, value in weights:
            if name == "weight":
                self.weight.copy_(value)
            else:
                assert name == "expert.gate_proj"
                self.experts._load_w13(
                    self.experts.w13_weight.data[0],
                    0,
                    "w1",
                    value,
                    0,
                    load_full=True,
                )
            loaded.add(name)
        return loaded


class Client:
    def __init__(self, pipe):
        self.pipe = pipe

    def __getattr__(self, method):
        def call(*args):
            self.pipe.send((method, args))
            if not self.pipe.poll(45):
                raise TimeoutError(method)
            assert self.pipe.recv() == "ok", method

        return call


def receiver(pipe, ordinal):
    load_general_plugins()
    torch.npu.set_device(ordinal)
    device = torch.device("npu", ordinal)
    model = Model(device)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_index=0, world_size=1, rank=0, pipeline_parallel_size=1, enable_eplb=False
        ),
        model_config=SimpleNamespace(quantization=None),
    )
    engine = WeightTransferEngineFactory.create_engine(WeightTransferConfig(backend="sparse_hccl"), cfg, device, model)
    rounds = 0
    while pipe.poll(70):
        method, args = pipe.recv()
        if method == "init_weight_transfer_engine":
            with patch(
                "vllm_ascend.ascend_config.get_ascend_config",
                return_value=SimpleNamespace(weight_nz_mode=0, enable_fused_mc2=0),
            ):
                engine.init_transfer_engine(engine.parse_init_info(args[0]))
            assert type(engine.model_update_group).__name__ == "PyHcclCommunicator"
        elif method == "shutdown_weight_transfer_engine":
            engine.shutdown()
            assert rounds == 2, rounds
            pipe.send("ok")
            return
        else:
            with patch(
                "vllm_ascend.ascend_config.get_ascend_config",
                return_value=SimpleNamespace(weight_nz_mode=0, enable_fused_mc2=0),
            ):
                getattr(engine, method)(*args)
            if method == "finish_weight_update":
                rounds += 1
                expected = [0, 27, 2, 3, 4, -15, 6, 7] if rounds == 1 else [0, 27, 2, 39, 4, -15, 6, 7]
                actual = model.weight.cpu().tolist()
                assert actual == expected, (actual, expected)
                expert = model.experts.w13_weight
                assert expert.shape == (1, 4, 6)
                assert expert.data_ptr() == model.expert_ptr
                expected_expert = torch.zeros((1, 4, 6), dtype=torch.bfloat16)
                expected_expert[0, 3, 1] = 51
                torch.testing.assert_close(expert.cpu(), expected_expert, rtol=0, atol=0)
                print(f"receiver card {ordinal} round {rounds}: {actual}; MoE layout and storage verified", flush=True)
        pipe.send("ok")
    raise TimeoutError("receiver")


def main():
    load_general_plugins()
    src, dst = map(int, os.environ["SPARSE_HCCL_TEST_CARDS"].split(","))
    assert src != dst
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=receiver, args=(child, dst))
    worker.start()
    child.close()
    try:
        torch.npu.set_device(src)
        device = torch.device("npu", src)
        client = Client(parent)
        engine = WeightTransferTrainerFactory.trainer_init(
            init_info=SparseHCCLTrainerInitInfo(rank=0, master_address="127.0.0.1", master_port=port, world_size=2),
            client=client,
        )
        assert type(engine.model_update_group).__name__ == "PyHcclCommunicator"
        indices = torch.tensor([1, 0, 5, 0], dtype=torch.int32, device=device)[::2]
        values = torch.tensor([27, 0, -15, 0], dtype=torch.bfloat16, device=device)[::2]
        engine.send_weights(
            [
                SparseWeightPatch("weight", indices, values, (8,)),
                SparseWeightPatch(
                    "expert.gate_proj",
                    torch.tensor([7], dtype=torch.int32, device=device),
                    torch.tensor([51], dtype=torch.bfloat16, device=device),
                    (3, 4),
                ),
            ]
        )
        engine.send_weights([])
        client.start_weight_update()
        engine.send_weight_chunk(
            [
                SparseWeightPatch(
                    "weight",
                    torch.tensor([3], dtype=torch.int32, device=device),
                    torch.tensor([39], dtype=torch.bfloat16, device=device),
                    (8,),
                )
            ]
        )
        client.finish_weight_update()
        client.shutdown_weight_transfer_engine()
        engine.shutdown()
        print(f"PASS: sparse HCCL trainer card {src} -> receiver card {dst}", flush=True)
        worker.join(timeout=10)
        assert worker.exitcode == 0, worker.exitcode
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
