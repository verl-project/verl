# vLLM weight transfer tests

The tests compare a cold load with live updates from the same synthetic BF16 checkpoint. No pretrained weights or tokenizer downloads are needed.

| Path | Responsibility |
| --- | --- |
| `models/` | Reduced model configurations, checkpoint names and shapes, and CPU layout tests |
| `checkpoint.py` | Deterministic safetensors shards and a replayable actor parameter stream |
| `reference.py` | Offline vLLM startup and greedy token IDs with their log probabilities |
| `ipc/` | Colocated trainers and rollout workers using native vLLM IPC |
| [`hccl/`](hccl/) | Separate trainer and rollout devices for future native HCCL cases |

## Run GLM-5.3-Flash

Run from the repository root with Transformers 5.19 and about 5 GB of temporary disk space. The same TP2 test runs on two visible CUDA GPUs or two Ascend NPUs with device IPC. Use a vLLM build that supports `Glm5NextForCausalLM` and native IPC on your hardware. Ascend also requires a compatible vLLM-Ascend build with the `npu_ipc` trainer and worker plugins.

```bash
d=tests/workers/rollout/rollout_vllm/weight_transfer
python -m pytest -q "$d/models" "$d/test_checkpoint_on_cpu.py"

# Run the same test on the available platform.
CUDA_VISIBLE_DEVICES=0,1 python -m pytest -s "$d/ipc/test_vllm_glm53_flash.py"
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -s "$d/ipc/test_vllm_glm53_flash.py"
```

In a colocated verl run, select `actor_rollout_ref.rollout.checkpoint_engine.backend=vllm_ipc`. Each trainer and rollout worker resolves the backend from its verl device type at initialization. CUDA uses `ipc` and Ascend uses `npu_ipc`. The default `naive` path is unchanged. The packed NPU buffer must hold the largest individual tensor. The default 2048 MiB fits the GLM embedding and LM head individually.

## Add a model

Put the model's configuration and checkpoint mapping in `models/<model>.py`. Check the layout on CPU, including persistent buffers and any fused projections. For IPC, use the `ipc_device` fixture in one test under `ipc/`, generate the checkpoint once and call `check_ipc` with the model-specific engine arguments. The shared runner handles device placement, process groups and the two reloads.
