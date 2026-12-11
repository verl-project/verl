# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
"""Two CPU ranks: validate DP-only Gloo checks without importing NPU/vLLM.

Run on the two authorized hosts with --rank 0/1 and a shared --init-method.
The production extension is imported with lightweight vLLM initialization
stubs, while all communication and mismatch detection use real PyTorch Gloo.
"""

import argparse
import importlib.util
import os
import sys
import types
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--init-method", required=True)
    parser.add_argument("--extension", type=Path, required=True)
    args = parser.parse_args()
    dist.init_process_group(
        "gloo", init_method=args.init_method, rank=args.rank, world_size=2, timeout=timedelta(seconds=45)
    )
    original_new_group = dist.new_group
    original_level = dist.get_debug_level()

    class Coordinator:
        def __init__(
            self,
            group_ranks,
            local_rank,
            torch_distributed_backend,
            use_device_communicator,
            use_message_queue_broadcaster=False,
            group_name=None,
            use_all2all=False,
        ):
            self.cpu_group = dist.new_group(group_ranks[0], backend="gloo", timeout=timedelta(seconds=30))

    for name in [
        "vllm",
        "vllm.distributed",
        "vllm.distributed.parallel_state",
        "verl",
        "verl.workers",
        "verl.workers.rollout",
        "verl.workers.rollout.vllm",
        "verl.workers.rollout.vllm.utils.vllm_utils",
    ]:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
        if "." in name:
            parent, leaf = name.rsplit(".", 1)
            setattr(sys.modules[parent], leaf, module)
    ps = sys.modules["vllm.distributed.parallel_state"]
    ps.init_world_group = lambda *a, **k: None
    ps.GroupCoordinator = Coordinator

    def group_factory(
        group_ranks,
        local_rank,
        backend,
        use_message_queue_broadcaster=False,
        group_name=None,
        use_device_communicator=True,
        use_all2all=False,
    ):
        return ps.GroupCoordinator(
            group_ranks,
            local_rank,
            backend,
            use_device_communicator,
            use_message_queue_broadcaster,
            group_name,
            use_all2all,
        )

    ps.init_model_parallel_group = group_factory
    sys.modules["verl.workers.rollout.vllm.utils.vllm_utils"].vLLMColocateWorkerExtension = object
    os.environ["VERL_KIMI_DP_GLOO_VALIDATE"] = "1"
    spec = importlib.util.spec_from_file_location("production_gate_under_test", args.extension)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)

    # Match Ascend's late replacement of the coordinator constructor without
    # calling the original constructor that an early class hook had patched.
    class Replacement:
        def __init__(self, *args, **kwargs):
            self.cpu_group = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=30))

    ps.GroupCoordinator = Replacement
    tp = ps.init_model_parallel_group([[0, 1]], args.rank, "gloo", group_name="tp")
    dp = ps.init_model_parallel_group([[0, 1]], args.rank, "gloo", group_name="dp")
    tp_backend = type(tp.cpu_group._get_backend(torch.device("cpu"))).__name__
    dp_backend = type(dp.cpu_group._get_backend(torch.device("cpu"))).__name__
    assert tp_backend == "ProcessGroupGloo", tp_backend
    assert dp_backend == "_ProcessGroupWrapper", dp_backend
    assert dist.new_group is original_new_group
    assert dist.get_debug_level() == original_level
    for step in range(1000):
        tensor = torch.zeros(6, 2, dtype=torch.int32, device="cpu")
        tensor[:, args.rank] = step + 1
        dist.all_reduce(tensor, group=dp.cpu_group)
        assert torch.all(tensor == step + 1), (args.rank, step, tensor)
    mismatch_caught = False
    try:
        dist.all_reduce(torch.zeros(12 + args.rank), group=dp.cpu_group)
    except RuntimeError as exc:
        mismatch_caught = "mismatch" in str(exc).lower()
        print("EXPECTED_SHAPE_MISMATCH", args.rank, str(exc)[:500], flush=True)
    assert mismatch_caught, "The checker failed to detect differing shapes"
    print(
        "GLOO_CONTROL_VALIDATION_PASS",
        args.rank,
        "1000_valid_reductions",
        "tp_unwrapped",
        "dp_checked",
        "mismatch_detected",
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
