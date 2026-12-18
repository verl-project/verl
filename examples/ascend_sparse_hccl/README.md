# Ascend Sparse HCCL launches

Run inside the Ascend container from a checkout of this branch. For the image
checkout at Ascend commit `a02a95ca4`, apply
[vllm-ascend-sparse-hccl-v030-image.patch](../../docker/ascend/patches/vllm-ascend-sparse-hccl-v030-image.patch)
in the vLLM Ascend source tree. Set `VLLM_ASCEND_ROOT` to that patched checkout.
Both launchers source the CANN Toolkit and ATB scripts.

```bash
export VLLM_ASCEND_ROOT=/path/to/patched/vllm-ascend
bash tests/special_npu/run_sparse_hccl_smoke.sh
bash examples/ascend_sparse_hccl/run_qwen3_30b_a3b_mindspeed.sh data.seed=42
```

The smoke test uses NPU ordinals 0 and 8 by default. Set
`SPARSE_HCCL_TEST_CARDS` to two distinct visible ordinals on a smaller machine.
The training launcher keeps the 8+8 MindSpeed and vLLM settings from the
Qwen3-30B-A3B experiment and uses the image patch's native sparse protocol.
Set `SPARSE_HCCL_SKIP_SEED=False` if actor and rollout do not start from
identical weights. Override `MODEL_PATH`, `GSM8K_SOURCE` and `RUN_WORK_DIR` as
needed. The launcher can also use existing parquet files in `GSM8K_PARQUET`.

The fixed-length timing workload uses a hash reward for benchmarking.

```bash
TOTAL_TRAINING_STEPS=4 bash examples/ascend_sparse_hccl/run_qwen3_30b_a3b_mindspeed.sh data.seed=42 \
    data.max_response_length=256 actor_rollout_ref.rollout.response_length=256 \
actor_rollout_ref.rollout.ignore_eos=True \
reward.custom_reward_function.path=examples/ascend_sparse_hccl/benchmark_reward.py
```

The earlier 8+8 timing results used an optimized experimental receiver. The
native image patch was verified with the two-card smoke test.
