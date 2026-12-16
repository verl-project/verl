#!/usr/bin/env bash
# Two local GRPO steps. Source CANN first and select one idle NPU for a shared
# run or two for separate_async. No model download or external logging.
set -euo pipefail

: "${TRAIN_PYTHON:?Set the absolute training interpreter path}"
: "${ROLLOUT_PYTHON:?Set the absolute rollout interpreter path}"
: "${MODEL_PATH:?Set the local Qwen3-0.6B model directory}"
mode=${1:-sync}
extra=()
case "$mode" in
    sync) ;;
    colocate_async) extra=(trainer.v1.colocate_async.watermark_batches=1) ;;
    separate_async)
        extra=(
            actor_rollout_ref.rollout.nnodes=1
            actor_rollout_ref.rollout.n_gpus_per_node=1
            actor_rollout_ref.rollout.checkpoint_engine.backend=hccl_native
            trainer.v1.separate_async.parameter_sync_step=1
            trainer.v1.separate_async.watermark_batches=1
        ) ;;
    *) echo "Usage: $0 [sync|colocate_async|separate_async]" >&2; exit 2 ;;
esac

rundir=$(mktemp -d)
echo "Saving run artifacts to $rundir"
export RAY_TMPDIR="$rundir/ray" RAY_ADDRESS=local
# Let Ray set the device mask for workers even when the node exposes a nonzero ID.
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=""
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$RAY_TMPDIR"

cat > "$rundir/reward.py" <<'PY'
import hashlib


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    # Vary scores deterministically across short responses so GRPO has a learning signal.
    return hashlib.sha256(solution_str.encode()).digest()[0] / 255.0
PY

"$TRAIN_PYTHON" - "$rundir/toy.parquet" <<'PY'
import importlib.util
import sys

import pyarrow as pa
import pyarrow.parquet as pq

for pkg in ("vllm", "vllm_ascend"):
    assert importlib.util.find_spec(pkg) is None, f"{pkg} must be absent in the training environment"
rows = [
    {
        "data_source": "toy",
        "prompt": [{"role": "user", "content": f"Tell me a story about the number {i}."}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": str(i)},
        "extra_info": {"index": i},
    }
    for i in range(40)
]
pq.write_table(pa.Table.from_pylist(rows), sys.argv[1])
PY

"$TRAIN_PYTHON" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$rundir/toy.parquet" data.val_files="$rundir/toy.parquet" \
    data.train_batch_size=2 data.max_prompt_length=128 data.max_response_length=32 \
    data.filter_overlong_prompts=False data.dataloader_num_workers=0 \
    actor_rollout_ref.model.path="$MODEL_PATH" actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=1024 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=1024 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.max_model_len=256 actor_rollout_ref.rollout.max_num_seqs=8 \
    actor_rollout_ref.rollout.max_num_batched_tokens=512 actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128 \
    actor_rollout_ref.rollout.runtime.py_executable="$ROLLOUT_PYTHON" \
    ray_kwargs.ray_init.runtime_env.py_executable="$TRAIN_PYTHON" ray_kwargs.ray_init.num_cpus=32 \
    +ray_kwargs.ray_init.include_dashboard=False +ray_kwargs.ray_init.object_store_memory=2147483648 \
    reward.num_workers=1 reward.custom_reward_function.path="$rundir/reward.py" \
    trainer.use_v1=True trainer.v1.trainer_mode="$mode" trainer.device=npu trainer.n_gpus_per_node=1 trainer.nnodes=1 \
    trainer.total_training_steps=2 trainer.total_epochs=1 trainer.val_before_train=False trainer.resume_mode=disable \
    trainer.test_freq=-1 trainer.save_freq=-1 'trainer.logger=[console]' trainer.default_local_dir="$rundir/ckpt" \
    trainer.project_name=runtime trainer.experiment_name="$mode" hydra.run.dir="$rundir" \
    "${extra[@]}" "${@:2}" 2>&1 | tee "$rundir/trainer.log"

"$TRAIN_PYTHON" - "$rundir/trainer.log" <<'PY'
import math
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(errors="replace")
for step in (1, 2):
    match = re.search(rf"step:{step} - .*?actor/grad_norm:([^ ]+)", log)
    assert match, f"Missing training metrics for step {step}"
    norm = float(match[1])
    assert math.isfinite(norm) and norm > 0, (step, norm)
    print(f"Verified {step=} {norm=}")
PY
