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

import inspect

import megatron.core
import torch
from megatron.core import dist_checkpointing, mpu
from megatron.core.dist_checkpointing.strategies.fully_parallel import (
    FullyParallelLoadStrategyWrapper,
    FullyParallelSaveStrategyWrapper,
)
from megatron.core.dist_checkpointing.strategies.torch import (
    TorchDistLoadShardedStrategy,
    TorchDistSaveShardedStrategy,
)
from packaging import version


class _IsolatedSaveStrategy(TorchDistSaveShardedStrategy):
    """Bind the writer and its finalizer to the same private result queue."""

    def __init__(self, result_queues: list):
        super().__init__(backend="torch_dist", version=1)
        self._result_queues = result_queues

    def _get_save_and_finalize_callbacks(self, writer, save_state_dict_ret, *args, **kwargs):
        # MCore 0.15 and 0.19 assign a process-wide Manager queue during
        # planning. Replace it BEFORE MCore captures the writer's arguments.
        # A rank with no local buckets has no result to send or receive.
        if writer.results_queue is not None:
            manager = getattr(writer.results_queue, "_manager", None)
            if manager is None:
                raise RuntimeError("Cannot isolate Megatron checkpoint write results without a managed queue")
            writer.results_queue = manager.Queue()
            self._result_queues.append(writer.results_queue)
        return super()._get_save_and_finalize_callbacks(writer, save_state_dict_ret, *args, **kwargs)


def save_dist_checkpointing(
    sharded_state_dict,
    ckpt_path,
    async_save=False,
    content_metadata=None,
    *,
    result_queues: list | None = None,
):
    validate_sharding_integrity = True
    # Get checkpointing strategies
    save_strategy = (
        _IsolatedSaveStrategy(result_queues)
        if result_queues is not None
        else TorchDistSaveShardedStrategy(backend="torch_dist", version=1)
    )
    save_strategy = FullyParallelSaveStrategyWrapper(
        save_strategy, mpu.get_data_parallel_group(with_context_parallel=True)
    )

    # https://github.com/NVIDIA/Megatron-LM/blob/core_v0.14.0/megatron/core/optimizer/distrib_optimizer.py#L1109-L1123
    mcore_ge_014 = version.parse(megatron.core.__version__) >= version.parse("0.14.0")
    # Save model sharded state dicts
    save_kwargs = dict(
        sharded_strategy=save_strategy,
        async_sharded_save=async_save,
        validate_access_integrity=validate_sharding_integrity,
    )
    # Newer MCore defaults to NVRx when installed. Coordinated finalization
    # uses MCore's AsyncCallsQueue, so select the matching writer explicitly.
    if result_queues is not None and "async_strategy" in inspect.signature(dist_checkpointing.save).parameters:
        save_kwargs["async_strategy"] = "mcore"
    if content_metadata is not None:
        if mcore_ge_014:
            save_kwargs["content_metadata"] = content_metadata
    return dist_checkpointing.save(sharded_state_dict, ckpt_path, **save_kwargs)


def load_dist_checkpointing(sharded_state_dict, ckpt_dir):
    # Get checkpointing strategies
    load_strategy = TorchDistLoadShardedStrategy()
    load_strategy = FullyParallelLoadStrategyWrapper(
        load_strategy, mpu.get_data_parallel_group(with_context_parallel=True)
    )

    # Fix torch.load weights only error
    try:
        import transformer_engine as te

        torch.serialization.add_safe_globals([torch.optim.AdamW])
        torch.serialization.add_safe_globals([te.pytorch.optimizers.fused_adam.FusedAdam])
    except Exception:
        pass

    # Load model sharded state dicts
    state_dict = dist_checkpointing.load(sharded_state_dict, ckpt_dir, sharded_strategy=load_strategy)

    return state_dict
