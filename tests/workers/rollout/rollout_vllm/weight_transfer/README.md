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

Run from the repository root. The fixture uses Transformers 5.19. The device test needs two IPC-capable NPUs, matching vLLM and vLLM-Ascend builds with the `npu_ipc` trainer and worker plugins, and about 5 GB of temporary disk space.

```bash
d=tests/workers/rollout/rollout_vllm/weight_transfer
python -m pytest -q "$d/models"
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -s "$d/ipc/test_glm53_flash_on_npu.py"
```

In a colocated verl run, select `actor_rollout_ref.rollout.checkpoint_engine.backend=vllm_ipc`. This selects `npu_ipc` on Ascend and `ipc` on CUDA. The default `naive` path is unchanged. The packed NPU buffer must hold the largest individual tensor. The default 2048 MiB fits the GLM embedding and LM head individually.

## Add a model

Put the model's configuration and checkpoint mapping in `models/<model>.py`. Check the layout on CPU, including persistent buffers and any fused projections. In the transport directory, generate the checkpoint once and pass its path and model-specific engine arguments to the runner. Keep process groups, device placement and update sequencing out of the model fixture.
