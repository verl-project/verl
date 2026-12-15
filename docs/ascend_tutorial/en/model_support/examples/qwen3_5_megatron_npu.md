# Qwen3.5 Megatron NPU User Guide

Last updated: 09/29/2026.

This guide provides instructions for running the Qwen3.5-35B-A3B, Qwen3.5-122B-A10B, and Qwen3.5-397B-A17B GRPO samples on an Ascend NPU using verl, Megatron, and vLLM.

## Version Requirements

The following table applies to the A3 environment for verl v0.9.1, where both vLLM and vLLM-Ascend are version 0.23.0. For the source code versions of each component, refer to the [v0.9.1 installation script](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/scripts/install_vllm_mcore_npu.sh).

| Component | Version |
| --- | --- |
| Python | 3.12 |
| CANN | 9.1.0 |
| torch / torch_npu | 2.10.0 / 2.10.0.post4 |
| vLLM / vLLM-Ascend | 0.23.0 / 0.23.0 |
| transformers | 5.10.4 |
| Megatron-LM / MindSpeed / MegatronAdaptor | `core_r0.18.0` |
| Megatron-Bridge | `v0.5.0` |
| MindSpeed-Bridge | Repository default branch (no fixed tag/commit) |

If you enable Megatron, the script also installs TransformerEngineNPU and MindSpeed-Ops. In the table, `core_r0.18.0` is a Git reference. `pip show` displays the Python package version. To verify the source code version, check the Git commit checked out in the corresponding repository.

Before running the NPU, mount the driver and CANN libraries in the actual training container and load the installed CANN environment:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import torch, torch_npu; assert torch.npu.is_available(); print(torch.npu.device_count())"
```

## Models and scripts

The following script paths are relative to the root directory of the verl v0.9.1 repository.

| model             | HF model | script |
|-------------------| --- | --- |
| Qwen3.5-35B-A3B   | `Qwen/Qwen3.5-35B-A3B` | `examples/grpo_trainer/run_qwen3_5_35b_megatron.sh` |
| Qwen3.5-122B-A10B | `Qwen/Qwen3.5-122B-A10B` | `examples/grpo_trainer/run_qwen3_5_122b_a10b_megatron.sh` |
| Qwen3.5-397B-A17B | `Qwen/Qwen3.5-397B-A17B` | `examples/grpo_trainer/run_qwen3_5_397b_megatron.sh` |

## Hardware and parallel configuration

The sample script uses the following NPU configuration by default. You can override it by using environment variables with the same name:

| model | nnodes | devices per node | TP | PP | CP | EP | ETP | GEN_DP | GEN_TP | GEN_EP |
| --- |--------| --- | --- | --- | --- |----| --- |---|----|----|
| Qwen3.5-35B-A3B | 1 | 16 | 2 | 2 | 1 | 8  | 1 | 1 | 8 | 1 |
| Qwen3.5-122B-A10B | 4 | 16 | 2 | 4 | 1 | 16 | 1 | 16 | 2 | 32 |
| Qwen3.5-397B-A17B | 16 | 16 | 2 | 4 | 1 | 64 | 1 | 16 | 16 | 256 |

The above is a reference configuration. It does not mean that every server has 16 devices. You must set both `NDEVICES_PER_NODE` and the Ray `NPUS_PER_NODE` to the actual number of visible logical NPUs. Re-verify the divisibility and memory conditions for TP/PP/CP/EP, world size, and batch. Do not reduce the number of devices without considering the model memory requirements. Large models still require multiple nodes.

## Data and Model Preparation

The script uses the Geo3K dataset by default and downloads it to `$HOME/data/geo3k`:

```bash
hf download tyzhu/geo3k --repo-type dataset --local-dir $HOME/data/geo3k
```

You can use a Hugging Face model name for the model weights, or download them to a local path in advance:

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir /path/to/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-122B-A10B --local-dir /path/to/Qwen3.5-122B-A10B
hf download Qwen/Qwen3.5-397B-A17B --local-dir /path/to/Qwen3.5-397B-A17B
```

`$HOME/data/geo3k` is the example download location. You can override it with the training/testing variables below if you already have the data. You must replace all `/path/to/...` with the actual model directory containing the corresponding `config.json`, tokenizer, and weights. Only download the models you plan to run. The NPU branch of the script directly uses the current Python environment, while the GPU branch uses `uv run`.

## Start training

Before training, start the Ray cluster. For general multi-node instructions, refer to [Multinode Training](../../../../start/multinode.rst). For Ascend multi-node script examples, refer to [Ascend SGLang Best Practices](ascend_sglang_best_practices.rst).

The minimal startup method is as follows. For single-machine tasks, execute only the head node command. For multi-machine tasks, execute the worker node command on the other nodes. Keep `MASTER_ADDR` consistent across all nodes, and set `CURRENT_IP` to the IP address of the current node.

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

After verifying that the number of NPU resources is as expected using `ray status`, run the training script on the master node. By default, Qwen3.5-35B-A3B requires 16 NPU resources, and Qwen3.5-122B-A10B requires 64 NPU resources.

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

bash examples/grpo_trainer/run_qwen3_5_122b_a10b_megatron.sh
```

If you need to override the data, save path, or parallel configuration:

```bash
DEVICE=npu \
HF_MODEL_PATH=/path/to/Qwen3.5-122B-A10B \
train_files=/path/to/train.parquet \
test_files=/path/to/test.parquet \
save_path=/path/to/checkpoints \
NDEVICES_PER_NODE=16 \
nnodes=4 \
bash examples/grpo_trainer/run_qwen3_5_122b_a10b_megatron.sh
```

### Qwen3.5-397B-A17B

```bash
export DEVICE=npu
export HF_MODEL_PATH=/path/to/Qwen3.5-397B-A17B

bash examples/grpo_trainer/run_qwen3_5_397b_megatron.sh
```

If you need to override the data, save path, or parallel configuration:

```bash
DEVICE=npu \
HF_MODEL_PATH=/path/to/Qwen3.5-397B-A17B \
train_path=/path/to/train.parquet \
test_path=/path/to/test.parquet \
save_path=/path/to/checkpoints \
NDEVICES_PER_NODE=16 \
nnodes=16 \
bash examples/grpo_trainer/run_qwen3_5_397b_megatron.sh
```

## Precautions

- The script automatically identifies the NPU environment using `torch_npu`. To manually specify the environment, set `DEVICE=npu`.
- The NPU branch of the 35B script additionally sets `use_remove_padding=True` and `use_dynamic_bsz=True` to enable packed sequence. This works in conjunction with MindSpeed-Bridge and `use_ascend_gdn=True`. The 122B and 397B scripts do not apply this override and retain `use_remove_padding=False` and `use_dynamic_bsz=False`. The three CUDA examples do not use packed sequence.
- The NPU branch sets Ascend adaptation parameters such as `use_flash_attn=True` and `moe_token_dispatcher_type=alltoall`.
