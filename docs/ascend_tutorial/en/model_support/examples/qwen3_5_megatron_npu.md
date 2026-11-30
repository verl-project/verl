# Qwen3.5 Megatron NPU Usage Guide

Last updated: 11/17/2026.

This document guides you through running Qwen3.5-35B-A3B, Qwen3.5-122B-A10B and Qwen3.5-397B-A17B GRPO examples on Ascend NPU using verl + Megatron + vLLM.

## Version Requirements

Use the dependency combination from the [vLLM NPU Installation Script](../../../../../scripts/install_vllm_mcore_npu.sh):

| Component | Version |
| --- | --- |
| Python | 3.12 |
| CANN | 9.2.1 |
| torch / torch_npu | 2.10.0 / 2.10.0.post7 |
| vLLM / vLLM-Ascend | 0.30.0 / 0.30.0 |
| triton-ascend | 3.6.0.post2 |
| transformers | 5.14.1 |
| xgrammar | `>=0.2.1,<1.0.0` |
| Megatron-LM | `core_v0.18.2` |
| MindSpeed / MegatronAdaptor | `26.2.0_core_r0.18.0` |
| Megatron-Bridge | `v0.5.0` |
| MindSpeed-Bridge | `26.2.0_v0.5.0` |

The installation script also installs TransformerEngineNPU and MindSpeed-Ops. Note that the linked [Ascend Installation Guide](../../get_start/install_guidance.rst) states the 0.30.0 dependency set currently cannot satisfy both constraint sets (vLLM requires `fastapi>=0.133.0,<0.137.0` while vLLM-Ascend requires `<0.124.0`); for a runnable environment use the published verl v0.9.1 image with its matching vLLM 0.23.0 stack, or first select upstream-compatible revisions and verify with `pip check` and a serving smoke test.

## Models and Scripts

| model             | HF model | script |
|-------------------| --- | --- |
| Qwen3.5-35B-A3B   | `Qwen/Qwen3.5-35B-A3B` | `examples/grpo_trainer/run_qwen3_5_35b_megatron.sh` |
| Qwen3.5-122B-A10B | `Qwen/Qwen3.5-122B-A10B` | `examples/ascend_extras/grpo_trainer/run_qwen3_5_122b_a10b_32k_megatron.sh` |
| Qwen3.5-397B-A17B | `Qwen/Qwen3.5-397B-A17B` | `examples/grpo_trainer/run_qwen3_5_397b_megatron.sh` |

## Hardware and Parallel Configuration

The example scripts use the following default NPU configuration, which can be overridden through environment variables with the same name:

| model | nnodes | devices per node | TP | PP | CP | EP | ETP | GEN_DP | GEN_TP | GEN_EP |
| --- |--------| --- | --- | --- | --- |----| --- |---|----|----|
| Qwen3.5-35B-A3B | 1 | 16 | 2 | 2 | 1 | 8  | 1 | 1 | 8 | 1 |
| Qwen3.5-122B-A10B | 4 | 16 | 2 | 4 | 4 | 16 | 1 | 1 | 16 | 1 |
| Qwen3.5-397B-A17B | 16 | 16 | 2 | 4 | 1 | 64 | 1 | 16 | 16 | 256 |

These are reference configurations, not a claim that every machine exposes 16 devices. Set `NPUS_PER_NODE` and `NNODES` to the actual visible logical NPU count and node count, and recompute valid TP/PP/CP/EP and batch settings for that world size. Do not reduce the device count without checking model memory and parallelism divisibility; larger models still require multiple nodes.

## Data and Model Preparation

The 35B and 397B scripts read the Geo3K dataset from `$HOME/data/geo3k` by default, while the 122B example reads `$HOME/verl/datasets/geo3k` by default:

```bash
hf download tyzhu/geo3k --repo-type dataset --local-dir $HOME/data/geo3k
```

You can use the Hugging Face model name for the model weights, or download them to a local path in advance:

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir /path/to/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-122B-A10B --local-dir /path/to/Qwen3.5-122B-A10B
hf download Qwen/Qwen3.5-397B-A17B --local-dir /path/to/Qwen3.5-397B-A17B
```

`$HOME/data/geo3k` is the example download location. Existing datasets may be used by overriding the train/test variables shown below. `/path/to/...` values must be replaced with actual model directories, each containing its own `config.json`, tokenizer files and weights; download only the models you intend to run. The NPU branches of these scripts use the active Python environment directly; their GPU branches use `uv run`.

## Start Training

Before training, you need to start the Ray cluster. For general multi-node instructions, see [Multinode Training](../../../../start/multinode.rst). For Ascend multi-node script examples, see [Ascend SGLang Best Practices](ascend_sglang_best_practices.rst).

Activate the CANN environment in the shell that starts Ray and the training scripts, and verify that the NPU is visible:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import torch, torch_npu; assert torch.npu.is_available()"
```

The minimal startup method is as follows. For single-node tasks, only the head node command needs to be executed; for multi-node tasks, the worker node command needs to be executed on other nodes. `MASTER_ADDR` must be consistent across all nodes, and `CURRENT_IP` should be set to the current node IP.

```bash
: "${MASTER_ADDR:?Export the head node IPv4 address}"
: "${CURRENT_IP:?Export this node IPv4 address}"
: "${NPUS_PER_NODE:?Export the visible logical NPU count}"

# head node
ray start --head --port 6766 --dashboard-host=$MASTER_ADDR --node-ip-address=$CURRENT_IP --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}'

# worker nodes, only needed for multi-node jobs
ray start --address="$MASTER_ADDR:6766" --node-ip-address=$CURRENT_IP --resources='{"NPU": '$NPUS_PER_NODE'}'

ray status
```

If the Ray cluster enforces token authentication, export `RAY_AUTH_MODE=disabled` before `ray start`, or run `RAY_AUTH_MODE=token ray status` with `RAY_AUTH_TOKEN` propagated to every node; otherwise `ray status` fails with `InvalidAuthToken`.

After confirming using `ray status` that the NPU resource count meets expectations, execute the training script on the master node. Qwen3.5-35B-A3B requires 16 NPU resources by default, and Qwen3.5-122B-A10B requires 64 NPU resources by default.

### Qwen3.5-35B-A3B

```bash
export DEVICE=npu
export HF_MODEL_PATH=/path/to/Qwen3.5-35B-A3B

bash examples/grpo_trainer/run_qwen3_5_35b_megatron.sh
```

If you need to override the data path:

```bash
DEVICE=npu \
HF_MODEL_PATH=/path/to/Qwen3.5-35B-A3B \
train_path=/path/to/train.parquet \
test_path=/path/to/test.parquet \
bash examples/grpo_trainer/run_qwen3_5_35b_megatron.sh
```

### Qwen3.5-122B-A10B

```bash
export DEVICE=npu
export HF_MODEL_PATH=/path/to/Qwen3.5-122B-A10B

bash examples/ascend_extras/grpo_trainer/run_qwen3_5_122b_a10b_32k_megatron.sh
```

If you need to override data, save path, or parallel configuration:

```bash
DEVICE=npu \
HF_MODEL_PATH=/path/to/Qwen3.5-122B-A10B \
train_path=/path/to/train.parquet \
test_path=/path/to/test.parquet \
NPUS_PER_NODE=16 \
NNODES=4 \
bash examples/ascend_extras/grpo_trainer/run_qwen3_5_122b_a10b_32k_megatron.sh
```

### Qwen3.5-397B-A17B

```bash
export DEVICE=npu
export HF_MODEL_PATH=/path/to/Qwen3.5-397B-A17B

bash examples/grpo_trainer/run_qwen3_5_397b_megatron.sh
```

If you need to override data, save path, or parallel configuration:

```bash
DEVICE=npu \
HF_MODEL_PATH=/path/to/Qwen3.5-397B-A17B \
train_path=/path/to/train.parquet \
test_path=/path/to/test.parquet \
save_path=/path/to/checkpoints \
NPUS_PER_NODE=16 \
NNODES=16 \
bash examples/grpo_trainer/run_qwen3_5_397b_megatron.sh
```

## Precautions

- The script automatically detects the NPU environment using `torch_npu`; to specify manually, set `DEVICE=npu`.
- The GPU path keeps `use_remove_padding=False` and `use_dynamic_bsz=False`, while the NPU branches of the 35B and 122B scripts enable packing (`use_remove_padding=True`, `use_dynamic_bsz=True`).
- The NPU branch sets `use_flash_attn=True`, `moe_token_dispatcher_type=alltoall`, and other Ascend adaptation parameters.
