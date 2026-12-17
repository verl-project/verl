# vLLM weight transfer tests

The tests compare live updates against cold loads of synthetic BF16 checkpoints. No pretrained weights or tokenizer downloads are needed.

| Path | Responsibility |
| --- | --- |
| `models/` | Reduced model configurations, checkpoint names and shapes, and CPU layout tests |
| `checkpoint.py` | Deterministic safetensors shards and a replayable actor parameter stream |
| `reference.py` | Offline vLLM startup and greedy token IDs with their log probabilities |
| `ipc/` | Colocated trainers and rollout workers using native vLLM IPC |
| [`hccl/`](hccl/) | One shared NCCL/HCCL broadcast test with separate trainer and rollout devices |

Select `actor_rollout_ref.rollout.checkpoint_engine.backend` according to the device layout. Trainer and rollout resolve the native backend at initialization. The default remains `naive`.

| Layout | verl backend | CUDA | Ascend |
| --- | --- | --- | --- |
| Colocated | `vllm_ipc` | `ipc` | `npu_ipc` |
| Separate devices, full weights | `vllm_nccl` | `nccl` | `hccl` |

## Run GLM-5.3-Flash

Run from the repository root with Transformers 5.19 or later and a vLLM build that supports `Glm5NextForCausalLM` and native weight transfer. Ascend also requires a compatible vLLM-Ascend build with the `npu_ipc` or `hccl` trainer and worker plugins. Allow about 10 GB of temporary space for the two checkpoints shared across the test session.

```bash
d=tests/workers/rollout/rollout_vllm/weight_transfer
python -m pytest -q "$d/models" "$d/test_checkpoint_on_cpu.py"

# Run both tests on the available platform, or select one directory.
CUDA_VISIBLE_DEVICES=0,1 python -m pytest -s "$d/ipc" "$d/hccl"
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -s "$d/ipc" "$d/hccl"
```

IPC uses two colocated ranks and a TP2 rollout. It checks two level-2 sleep and reload cycles (A, B) and verifies that the rollout fully wakes after each update. Broadcast uses a TP1 rollout on the first device and a trainer on the second. It checks three consecutive updates (A, B, A) on a single communicator. Both compare greedy token IDs and log probabilities with the corresponding cold load.

Both tests run packed and unpacked transfers. Use `-k unpacked` to run only the unpacked cases, or `-k "not unpacked"` for packed only. The default 2048 MiB packed buffer fits the GLM embedding and LM head individually. The Ascend HCCL trainer does not support `use_load_plan=True`.

## Add a model

Put the model's configuration and checkpoint mapping in `models/<model>.py`. Check the layout on CPU, including persistent buffers and any fused projections. Generate two checkpoints with different seeds for both runners. For IPC, use `ipc_device` and a fresh Gloo store path under `tmp_path`. For broadcast, use `two_devices`. Keep the model arguments identical for cold loads and live updates.
