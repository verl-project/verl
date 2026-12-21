# vLLM weight transfer tests

The tests compare live updates against cold loads of synthetic BF16 checkpoints. No pretrained weights or tokenizer downloads are needed.

| Path | Responsibility |
| --- | --- |
| `models/` | Reduced model configurations, checkpoint names and shapes, and CPU layout tests |
| `checkpoint.py` | Deterministic safetensors shards and a replayable actor parameter stream |
| `reference.py` | Offline vLLM startup and greedy token IDs with their log probabilities |
| `ipc/` | Colocated trainers and rollout workers using native vLLM IPC |
| [`hccl/`](hccl/test_vllm_broadcast.py) | One shared NCCL/HCCL broadcast test with separate trainer and rollout devices |

Select `actor_rollout_ref.rollout.checkpoint_engine.backend` according to the device layout. Trainer and rollout resolve the native backend at initialization. The default remains `naive`.

| Layout | verl backend | CUDA | Ascend |
| --- | --- | --- | --- |
| Colocated | `vllm_ipc` | `ipc` | `npu_ipc` |
| Separate devices, full weights | `vllm_nccl` | `nccl` | `hccl` |

On Ascend, `vllm_nccl` requires a vLLM-Ascend build that exports `HCCLTrainerInitInfo` and registers the `hccl` trainer. The `releases/v0.30.0` branch used by verl's Ascend images supports the `npu_ipc` trainer but lacks the HCCL trainer API. For HCCL, use a build that includes this API (for example, `releases/v0.34.0`) with its matching vLLM version.

On Ascend, three-stage updates (`start_weight_update`, `update_weights`, `finish_weight_update`) via `npu_ipc` and `hccl` require unquantized weights. This check does not apply to GPU `ipc` or `nccl`, or to `naive` updates. The trainer preserves the exported dtype, including FP16, BF16 and FP32. The GLM tests below use BF16.

Both IPC backends require pickle serialization for device handles. Use them only with trusted peers. If `VLLM_ALLOW_INSECURE_SERIALIZATION` is unset, verl defaults it to `1` for IPC. An explicit `0` stops IPC startup and leaves the setting unchanged.

## Run GLM-5.3-Flash

Run from the repository root with Transformers 5.19 or later and a vLLM build that supports `Glm5NextForCausalLM` and native weight transfer. Ascend also requires a compatible vLLM-Ascend build with the `npu_ipc` or `hccl` trainer and worker plugins. Allow about 10 GB of temporary space for the two checkpoints shared across the test session.

```bash
d=tests/workers/rollout/rollout_vllm/weight_transfer
python -m pytest -q "$d/models" "$d/test_checkpoint_on_cpu.py"

# Run both tests on the available platform, or select one directory.
CUDA_VISIBLE_DEVICES=0,1 python -m pytest -s "$d/ipc" "$d/hccl"
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -s "$d/ipc" "$d/hccl"
```

Both tests load A, B and A again into the same rollout. IPC uses two colocated ranks and a TP2 rollout. Each update includes level-2 sleep, weight reload and full wake-up. Broadcast uses a TP1 rollout on the first device and a trainer on the second, reusing one communicator.

After each update, every TP rank reports the names, shapes, dtypes and SHA-256 digests of all tensors in its model state dict. Weights, including fused experts the prompts never select, must match the same rank after a cold load. Greedy token IDs and log probabilities must also match exactly.

The BF16 checkpoints do not supply the scalar FP32 attention buffers `_k_scale`, `_v_scale`, `_q_scale` and `_prob_scale`. vLLM randomizes them during Dummy initialization. Each rank checks these buffers against its own pre-update snapshot on every round. Parameters with the same names still use the cold-load reference.

Both tests run packed and unpacked transfers. Use `-k unpacked` to run only the unpacked cases, or `-k "not unpacked"` for packed only. The default 2048 MiB packed buffer fits the GLM embedding and LM head individually. The Ascend HCCL trainer does not support `use_load_plan=True`.

The existing [verl HCCL checkpoint tests](../../../../checkpoint_engine/test_correctness_on_npu.py) exercise a different transport.

## Add a model

Add `models/<model>.py` with `model_config()`, `checkpoint_shapes(config)` and `rollout_kwargs(device)`. Check the tensor layout on CPU, including persistent buffers and fused projections. Register the module once in the `transfer_case` fixture in `conftest.py`. Both transports will run it with and without packing. Use `-k glm53_flash` to select the GLM cases.
