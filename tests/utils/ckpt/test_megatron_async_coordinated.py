# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Real 2-GPU Megatron-Core coordinated sync & native async_save integration tests.

Validates MegatronCheckpointManager + CheckpointCoordinator on real 2-GPU TP=2 GPTModel:
  1. Coordinated sync save (async_save=False, coordinated=True) -> atomic COMMIT.json publish.
  2. Native Megatron async_save=True + coordinated=True -> SOURCE_FROZEN -> live in-place GPU
     weight mutation -> poll_async_saves / wait_async_saves -> PERSISTED -> atomic COMMIT.json
     publish & atomic .trash/ GC under max_ckpt_to_keep=1.
  3. Brand-new clean 2-GPU process recovery via find_latest_ckpt_path() + unmodified
     MegatronCheckpointManager.load_checkpoint() -> 100% bit-exact pre-mutation weight match
     + 1 real non-zero gradient forward/backward/optimizer.step().
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import socket
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from transformers import Qwen2Config

megatron_core = pytest.importorskip("megatron.core")

from megatron.core import parallel_state as mpu  # noqa: E402
from megatron.core import tensor_parallel  # noqa: E402
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig  # noqa: E402
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec  # noqa: E402
from megatron.core.models.gpt.gpt_model import GPTModel  # noqa: E402
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer  # noqa: E402
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402

from tests.utils.ckpt._process_utils import run_phase  # noqa: E402
from verl.utils.misc.fs import find_latest_ckpt_path  # noqa: E402
from verl.workers.engine.checkpoint_lifecycle import (  # noqa: E402
    TRACKER_FILENAME,
    TRASH_DIRNAME,
    CheckpointCoordinator,
    ParticipantPlan,
    SaveStage,
    WorkerSaveReceipt,
    compute_file_artifact,
    fsync_file,
    read_commit_manifest,
)
from verl.workers.engine.megatron.utils.checkpoint_manager import MegatronCheckpointManager  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_megatron_stack(rank: int, world_size: int, async_save: bool, seed: int):
    torch.manual_seed(seed)
    tensor_parallel.model_parallel_cuda_manual_seed(seed)

    tcfg = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        use_cpu_initialization=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=world_size,
        pipeline_model_parallel_size=1,
    )
    model = GPTModel(
        config=tcfg,
        transformer_layer_spec=get_gpt_layer_local_spec(),
        vocab_size=256,
        max_sequence_length=64,
        position_embedding_type="rope",
    ).to(device=torch.device("cuda", rank), dtype=torch.bfloat16)
    ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=False, grad_reduce_in_fp32=True)
    ddp_model = DistributedDataParallel(tcfg, ddp_cfg, model)
    opt_cfg = OptimizerConfig(optimizer="adam", lr=1e-3, bf16=True, use_distributed_optimizer=False)
    optimizer = get_megatron_optimizer(opt_cfg, [ddp_model])
    scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=1e-3,
        max_lr=1e-3,
        min_lr=1e-4,
        lr_warmup_steps=0,
        lr_decay_steps=100,
        lr_decay_style="constant",
        start_wd=0.0,
        end_wd=0.0,
        wd_incr_steps=100,
        wd_incr_style="constant",
    )

    hf_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        architectures=["Qwen2ForCausalLM"],
    )
    cfg = OmegaConf.create(
        {
            "model": {"path": ""},
            "actor": {
                "megatron": {
                    "dist_ckpt_optim_fully_reshardable": True,
                    "distrib_optim_fully_reshardable_mem_efficient": False,
                }
            },
        }
    )
    ckpt_cfg = OmegaConf.create(
        {
            "save_contents": ["model", "optimizer", "extra"],
            "load_contents": ["model", "optimizer", "extra"],
            "async_save": async_save,
            "coordinated_commit": True,
        }
    )
    mgr = MegatronCheckpointManager(
        config=cfg,
        checkpoint_config=ckpt_cfg,
        model_config=hf_cfg,
        transformer_config=tcfg,
        role="actor",
        model=[ddp_model],
        arch="Qwen2ForCausalLM",
        hf_config=hf_cfg,
        param_dtype=torch.bfloat16,
        share_embeddings_and_output_weights=False,
        processing_class=None,
        optimizer=optimizer,
        optimizer_scheduler=scheduler,
        use_distributed_optimizer=False,
        use_dist_checkpointing=True,
    )
    return ddp_model, optimizer, scheduler, mgr


def _run_megatron_nonzero_step(ddp_model, optimizer, scheduler, rank: int, seed: int) -> float:
    torch.manual_seed(seed)
    device = torch.device("cuda", rank)
    tokens = torch.randint(0, 256, (2, 16), device=device)
    position_ids = torch.arange(16, device=device).unsqueeze(0).expand(2, -1)
    attention_mask = torch.ones((2, 1, 16, 16), dtype=torch.bool, device=device).tril()
    labels = torch.randint(0, 256, (2, 16), device=device)

    before = [p.detach().clone() for p in ddp_model.parameters() if p.requires_grad]
    ddp_model.zero_grad_buffer()
    optimizer.zero_grad()

    losses = ddp_model(tokens, position_ids, attention_mask, labels=labels)
    loss = losses.mean()
    loss.backward()
    ddp_model.finish_grad_sync()
    update_ok, grad_norm, _ = optimizer.step()
    assert update_ok, "Megatron optimizer.step() reported update_successful=False"
    assert grad_norm is not None and float(grad_norm) > 0.0, f"Expected non-zero grad_norm, got {grad_norm}"
    scheduler.step(increment=1)

    max_delta = max(
        float((p.detach() - b).abs().max().item())
        for p, b in zip((p for p in ddp_model.parameters() if p.requires_grad), before, strict=True)
    )
    assert max_delta > 0.0, "Expected non-zero parameter update after Megatron optimizer.step()"
    return max_delta


def _param_sha256(ddp_model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(ddp_model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _make_megatron_participants(world_size: int) -> list[ParticipantPlan]:
    plans = [
        ParticipantPlan(
            role="actor",
            rank=r,
            world_size=world_size,
            backend="megatron_dist",
            saved_contents=("model", "optimizer", "extra"),
            required_files=(),
            allow_empty_files=(r != 0),
            shared_file_owner=(r == 0),
        )
        for r in range(world_size)
    ]
    plans.append(
        ParticipantPlan(
            role="driver",
            rank=0,
            world_size=1,
            backend="driver",
            saved_contents=("dataloader",),
            required_files=("data.pt",),
        )
    )
    return plans


def _save_phase_worker(
    rank: int,
    world_size: int,
    master_port: int,
    root_dir: str,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    mpu.initialize_model_parallel(tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1)
    coord: CheckpointCoordinator | None = None
    try:
        ddp_model, optimizer, scheduler, mgr = _build_megatron_stack(
            rank=rank, world_size=world_size, async_save=False, seed=100
        )
        if rank == 0:
            coord = CheckpointCoordinator(root_path=root_dir, run_id="mcore_run", max_ckpt_to_keep=1)

        # ---- Step 1: Coordinated Sync Save ----
        _run_megatron_nonzero_step(ddp_model, optimizer, scheduler, rank, seed=101)
        plan1_box: list[dict[str, Any] | None] = [None]
        if rank == 0:
            assert coord is not None
            p1, stg1 = coord.create_attempt(1, _make_megatron_participants(world_size), artifact_kind="resumable_train")
            plan1_box[0] = {"run_id": p1.run_id, "attempt_id": p1.attempt_id, "staging_dir": stg1}
        dist.broadcast_object_list(plan1_box, src=0)
        p1_info = plan1_box[0]
        assert p1_info is not None

        t_sync0 = time.monotonic_ns()
        rec1 = mgr.save_checkpoint(
            local_path=os.path.join(p1_info["staging_dir"], "actor"),
            global_step=1,
            max_ckpt_to_keep=1,
            coordinated=True,
            run_id=p1_info["run_id"],
            attempt_id=p1_info["attempt_id"],
            staging_root=p1_info["staging_dir"],
            role="actor",
            storage_domain="local",
        )
        sync_ms = (time.monotonic_ns() - t_sync0) / 1e6
        assert rec1 is not None and rec1.stage == SaveStage.PERSISTED

        # Worker must NOT have written latest_checkpointed_iteration.txt before Driver commits
        assert not os.path.exists(os.path.join(root_dir, TRACKER_FILENAME))

        all_recs1: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(all_recs1, rec1.to_dict())
        if rank == 0:
            assert coord is not None
            for rd in all_recs1:
                coord.record_receipt(WorkerSaveReceipt.from_dict(rd))
            dp1 = os.path.join(p1_info["staging_dir"], "data.pt")
            torch.save({"step": 1}, dp1)
            fsync_file(dp1)
            drec1 = WorkerSaveReceipt(
                run_id=p1_info["run_id"],
                attempt_id=p1_info["attempt_id"],
                global_step=1,
                role="driver",
                rank=0,
                world_size=1,
                storage_domain="local",
                stage=SaveStage.PERSISTED,
                files=(compute_file_artifact(dp1, p1_info["staging_dir"]),),
            )
            assert coord.record_receipt(drec1) == SaveStage.COMMITTED
            assert read_commit_manifest(os.path.join(root_dir, "global_step_1")) is not None
        dist.barrier()

        # ---- Step 2: Native Megatron async_save=True + Coordinated + Live Mutation ----
        mgr.checkpoint_config.async_save = True
        _run_megatron_nonzero_step(ddp_model, optimizer, scheduler, rank, seed=102)
        torch.cuda.synchronize()
        pre_mutation_sha = _param_sha256(ddp_model)

        plan2_box: list[dict[str, Any] | None] = [None]
        if rank == 0:
            assert coord is not None
            p2, stg2 = coord.create_attempt(2, _make_megatron_participants(world_size), artifact_kind="resumable_train")
            plan2_box[0] = {"run_id": p2.run_id, "attempt_id": p2.attempt_id, "staging_dir": stg2}
        dist.broadcast_object_list(plan2_box, src=0)
        p2_info = plan2_box[0]
        assert p2_info is not None

        t_async0 = time.monotonic_ns()
        rec2_frozen = mgr.save_checkpoint(
            local_path=os.path.join(p2_info["staging_dir"], "actor"),
            global_step=2,
            max_ckpt_to_keep=1,
            coordinated=True,
            run_id=p2_info["run_id"],
            attempt_id=p2_info["attempt_id"],
            staging_root=p2_info["staging_dir"],
            role="actor",
            storage_domain="local",
        )
        async_fg_ms = (time.monotonic_ns() - t_async0) / 1e6
        assert rec2_frozen is not None and rec2_frozen.stage == SaveStage.SOURCE_FROZEN

        # The real MCore strategy must isolate model, optimizer and extra results.
        (active,) = mgr._coord_calls.values()
        aid, queues = active
        assert aid == p2_info["attempt_id"]
        if rank == 0:
            assert len(queues) == 3
        assert len({id(q) for q in queues}) == len(queues)

        # Immediately mutate live GPU weights in-place after SOURCE_FROZEN!
        with torch.no_grad():
            for p in ddp_model.parameters():
                p.add_(7.25)
        torch.cuda.synchronize()

        # A deadline reached on just one rank must stop all ranks before the next poll.
        assert not mgr._continue_waiting(pending=True, expired=rank == 0)
        assert mgr._continue_waiting(pending=rank == 0, expired=False)
        _ = mgr.poll_async_saves([p2_info["attempt_id"]])
        rec2_list = mgr.wait_async_saves([p2_info["attempt_id"]], timeout_s=120)
        async_total_ms = (time.monotonic_ns() - t_async0) / 1e6
        assert len(rec2_list) == 1 and rec2_list[0].stage == SaveStage.PERSISTED

        all_recs2: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(all_recs2, rec2_list[0].to_dict())
        if rank == 0:
            assert coord is not None
            for rd in all_recs2:
                coord.record_receipt(WorkerSaveReceipt.from_dict(rd))
            dp2 = os.path.join(p2_info["staging_dir"], "data.pt")
            torch.save({"step": 2}, dp2)
            fsync_file(dp2)
            drec2 = WorkerSaveReceipt(
                run_id=p2_info["run_id"],
                attempt_id=p2_info["attempt_id"],
                global_step=2,
                role="driver",
                rank=0,
                world_size=1,
                storage_domain="local",
                stage=SaveStage.PERSISTED,
                files=(compute_file_artifact(dp2, p2_info["staging_dir"]),),
            )
            assert coord.record_receipt(drec2) == SaveStage.COMMITTED
            # Under max_ckpt_to_keep=1, step 1 must now be atomically retired via .trash/
            assert not os.path.exists(os.path.join(root_dir, "global_step_1"))
            assert read_commit_manifest(os.path.join(root_dir, "global_step_2")) is not None
            assert Path(os.path.join(root_dir, TRACKER_FILENAME)).read_text(encoding="utf-8").strip() == "2"
            trash_dir = os.path.join(root_dir, TRASH_DIRNAME)
            if os.path.isdir(trash_dir):
                assert os.listdir(trash_dir) == []
        dist.barrier()

        result_queue.put(
            {
                "ok": True,
                "rank": rank,
                "pre_mutation_sha": pre_mutation_sha,
                "sync_ms": round(sync_ms, 2),
                "async_fg_ms": round(async_fg_ms, 2),
                "async_total_ms": round(async_total_ms, 2),
                "rank0_artifact_count": len(rec2_list[0].files),
            }
        )
    except BaseException as exc:  # noqa: BLE001
        import traceback

        result_queue.put({"ok": False, "rank": rank, "error": f"{exc}\n{traceback.format_exc()}"})
    finally:
        if coord is not None:
            coord.close()
        if dist.is_initialized():
            mpu.destroy_model_parallel()
            dist.destroy_process_group()


def _clean_restore_worker(
    rank: int,
    world_size: int,
    master_port: int,
    root_dir: str,
    expected_sha: str,
    result_queue: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    mpu.initialize_model_parallel(tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1)
    try:
        discovered = find_latest_ckpt_path(root_dir)
        assert discovered is not None and os.path.basename(discovered) == "global_step_2"

        ddp_model, optimizer, scheduler, mgr = _build_megatron_stack(
            rank=rank, world_size=world_size, async_save=False, seed=999
        )
        # Initialize lazy Torch Adam state (fallback when Apex FusedAdam is absent) before load_checkpoint overwrites it
        _run_megatron_nonzero_step(ddp_model, optimizer, scheduler, rank, seed=998)
        mgr.load_checkpoint(os.path.join(discovered, "actor"))
        torch.cuda.synchronize()

        restored_sha = _param_sha256(ddp_model)
        assert restored_sha == expected_sha, (
            f"Rank {rank} Megatron restored weights mismatch after live mutation: {restored_sha} != {expected_sha}"
        )
        max_delta = _run_megatron_nonzero_step(ddp_model, optimizer, scheduler, rank, seed=202)
        result_queue.put({"ok": True, "rank": rank, "restored_sha": restored_sha, "max_delta": max_delta})
    except BaseException as exc:  # noqa: BLE001
        import traceback

        result_queue.put({"ok": False, "rank": rank, "error": f"{exc}\n{traceback.format_exc()}"})
    finally:
        if dist.is_initialized():
            mpu.destroy_model_parallel()
            dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs")
def test_megatron_2gpu_coordinated_sync_and_async_live_mutation_restore(tmp_path: Path):
    root_dir = str(tmp_path / "mcore_ckpt_root")
    os.makedirs(root_dir, exist_ok=True)
    ctx = mp.get_context("spawn")

    # Phase 1: 2-GPU TP=2 coordinated sync + native async_save with live mutation
    port1 = _find_free_port()
    q1: mp.Queue = ctx.Queue()
    p1s = [ctx.Process(target=_save_phase_worker, args=(r, 2, port1, root_dir, q1)) for r in range(2)]
    run_phase(p1s)
    save_res = sorted([q1.get(timeout=10) for _ in range(2)], key=lambda x: x["rank"])
    for sr in save_res:
        assert sr["ok"], f"Megatron save rank {sr['rank']} failed:\n{sr.get('error')}"

    print(
        f"\n[MEGATRON 2-GPU LIVE] version={megatron_core.__version__} "
        f"sync_ms={save_res[0]['sync_ms']} async_fg_ms={save_res[0]['async_fg_ms']} "
        f"async_total_ms={save_res[0]['async_total_ms']} rank0_artifacts={save_res[0]['rank0_artifact_count']}",
        flush=True,
    )

    # Phase 2: Brand-new clean 2-GPU recovery verifying bit-exact pre-mutation weights + real grad step
    port2 = _find_free_port()
    q2: mp.Queue = ctx.Queue()
    p2s = [
        ctx.Process(
            target=_clean_restore_worker,
            args=(r, 2, port2, root_dir, save_res[r]["pre_mutation_sha"], q2),
        )
        for r in range(2)
    ]
    run_phase(p2s)
    rest_res = sorted([q2.get(timeout=10) for _ in range(2)], key=lambda x: x["rank"])
    for rr in rest_res:
        assert rr["ok"], f"Megatron restore rank {rr['rank']} failed:\n{rr.get('error')}"
        assert rr["max_delta"] > 0.0
