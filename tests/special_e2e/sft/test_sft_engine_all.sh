#!/usr/bin/env bash
set -xeuo pipefail

rm -rf ~/verl/test/log
mkdir -p ~/verl/test/log

export VERL_FILE_LOGGER_ROOT=~/verl/test/log
export MODEL_ID=${MODEL_ID:-Qwen/Qwen3-0.6B}
VPP_SIZE=${VPP_SIZE:-2}

# test with single gpu as golden
echo "run with single gpu as golden"
BACKEND=fsdp SP_SIZE=1 FSDP_SIZE=1 NUM_GPUS=1 FSDP_STRATEGY=fsdp VERL_FILE_LOGGER_PATH=~/verl/test/log/golden.jsonl bash tests/special_e2e/sft/run_sft_engine.sh

# test with fsdp 1
echo "run with sp2 fsdp_size2 num_gpus8 fsdp_strategy fsdp pad_mode no_padding"
BACKEND=fsdp SP_SIZE=2 FSDP_SIZE=2 NUM_GPUS=8 FSDP_STRATEGY=fsdp PAD_MODE=no_padding bash tests/special_e2e/sft/run_sft_engine.sh

# test with fsdp 2
echo "run with tilelang fused kernel sp2 fsdp_size2 num_gpus8 fsdp_strategy fsdp2"
BACKEND=fsdp SP_SIZE=2 FSDP_SIZE=2 NUM_GPUS=8 FSDP_STRATEGY=fsdp2 USE_FUSED_KERNELS=True FUSED_KERNEL_BACKEND=tilelang bash tests/special_e2e/sft/run_sft_engine.sh

# test with veomni
echo "run with tilelang fused kernel sp2 fsdp_size4 num_gpus8 fsdp_strategy fsdp2 backend veomni"
BACKEND=veomni SP_SIZE=2 FSDP_SIZE=4 NUM_GPUS=8 FSDP_STRATEGY=fsdp2 USE_FUSED_KERNELS=True FUSED_KERNEL_BACKEND=tilelang bash tests/special_e2e/sft/run_sft_engine.sh

# Keep a non-fused VeOmni run so every TileLang-enabled backend also retains
# coverage of its original output-head path.
echo "run without fused kernel sp2 fsdp_size4 num_gpus8 fsdp_strategy fsdp2 backend veomni"
BACKEND=veomni SP_SIZE=2 FSDP_SIZE=4 NUM_GPUS=8 FSDP_STRATEGY=fsdp2 bash tests/special_e2e/sft/run_sft_engine.sh


# Megatron sequence parallel is enabled by default when TP > 1, so this case
# jointly covers TileLang TP, sequence parallel, CP, PP, and optional VPP.
echo "run with tilelang fused kernel tp2 sp pp2 vpp${VPP_SIZE} cp2 num_gpus8"
BACKEND=megatron TP_SIZE=2 PP_SIZE=2 VPP_SIZE=${VPP_SIZE} CP_SIZE=2 NUM_GPUS=8 USE_FUSED_KERNELS=True FUSED_KERNEL_BACKEND=tilelang bash tests/special_e2e/sft/run_sft_engine.sh

# Keep the Ray Megatron run non-fused as the Megatron baseline.
echo "run with tp2 pp2 vpp2 cp2 num_gpus8 mode=ray"
BACKEND=megatron TP_SIZE=2 PP_SIZE=2 VPP_SIZE=${VPP_SIZE} CP_SIZE=2 NUM_GPUS=8 mode=ray bash tests/special_e2e/sft/run_sft_engine.sh

# test with torchtitan tp2 cp2 fsdp2 pad_to_length
# The torchtitan engine supports text-only models, so VLM runs set RUN_TORCHTITAN=0.
if [ "${RUN_TORCHTITAN:-1}" != 0 ]; then
    echo "run with torchtitan tp2 pp1 cp2 fsdp2 num_gpus8 pad_to_length"
    BACKEND=torchtitan TP_SIZE=2 PP_SIZE=1 CP_SIZE=2 FSDP_SIZE=2 NUM_GPUS=8 PAD_TO_LENGTH=True bash tests/special_e2e/sft/run_sft_engine.sh
    # Without pad_to_length the packed length has to be padded for flex CP by the engine itself, and
    # replicate-only data parallelism still has to average the gradients.
    echo "run with torchtitan cp2 replicate2 num_gpus4"
    BACKEND=torchtitan TP_SIZE=1 PP_SIZE=1 CP_SIZE=2 FSDP_SIZE=1 REPLICATE_SIZE=2 NUM_GPUS=4 bash tests/special_e2e/sft/run_sft_engine.sh
fi

# # test with automodel dp=2
# echo "run with automodel tp1 pp1 cp1 dp2 num_gpus2"
# BACKEND=automodel TP_SIZE=1 PP_SIZE=1 CP_SIZE=1 FSDP_SIZE=2 NUM_GPUS=2 bash tests/special_e2e/sft/run_sft_engine.sh

# # test with automodel tp2 dp=2
# echo "run with automodel tp2 pp1 cp1 dp2 num_gpus4"
# BACKEND=automodel TP_SIZE=2 PP_SIZE=1 CP_SIZE=1 FSDP_SIZE=2 NUM_GPUS=4 bash tests/special_e2e/sft/run_sft_engine.sh

python3 tests/special_e2e/sft/compare_sft_engine_results.py

rm -rf ~/verl/test/log
