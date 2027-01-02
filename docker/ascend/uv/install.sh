#!/usr/bin/env bash
# Run from / with the selected CANN base. Keep source paths used by Ascend CI.
set -eo pipefail
project=$(cd "$(dirname "$0")" && pwd)
export VIRTUAL_ENV="$project/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
arch=$(uname -m)
bash "$project/prepare.sh"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [[ $ROLLOUT_EXTRA == vllm-* ]]; then
    export LD_LIBRARY_PATH="/usr/local/Ascend/cann-9.3.0.P036/$arch-linux/devlib/linux/$arch:${LD_LIBRARY_PATH:-}"
    source /usr/local/Ascend/nnal/atb/set_env.sh
    export VLLM_TARGET_DEVICE=empty COMPILE_CUSTOM_KERNELS=1
else
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
    export MINDSPEED_BUILD_CATLASS=0
fi

# Keep CANN's system Python modules visible. Only the editable source builds
# below need an extra step after their dependencies have been synced.
uv venv --python 3.12 --system-site-packages "$VIRTUAL_ENV"
# Bash may have cached the base Python while sourcing CANN.
hash -r
uv sync --project "$project" --locked --extra "$TRAINING_EXTRA" --extra "$ROLLOUT_EXTRA" \
    --no-install-package megatron-bridge --no-install-package mindspeed-bridge --no-install-package vllm-ascend
python "$project/checkout.py" megatron-bridge "$TRAINING_EXTRA" Megatron-Bridge
python "$project/checkout.py" mindspeed-bridge "$TRAINING_EXTRA" MindSpeed-Bridge

if [[ $ROLLOUT_EXTRA == vllm-* ]]; then
    backend_version=$(python "$project/checkout.py" vllm-ascend "$ROLLOUT_EXTRA" vllm-ascend)
    git -C Megatron-Bridge apply --unidiff-zero "$project/megatron_bridge_qwen3_asr.patch"
    SETUPTOOLS_SCM_PRETEND_VERSION="$backend_version" uv pip install --no-build-isolation --no-deps -e vllm-ascend
    git -C vllm-ascend submodule status --recursive > "$project/submodules.txt"
else
    # uv already installed the NPU project editable. Keep the legacy CI path.
    ln -s "$project/sources/sglang" /sglang
    device=${ROLLOUT_EXTRA#sglang-}
    mfcli kernel install --soc-version "${device^^}"
    [[ $device != a5 ]] || device=950
    (
        mkdir sgl-kernel-npu && cd sgl-kernel-npu
        release="https://github.com/sgl-project/sgl-kernel-npu/releases/download/$SGLANG_KERNEL_NPU_TAG"
        wget -nv "$release/sgl-kernel-npu-$SGLANG_KERNEL_NPU_TAG-torch2.10.0-py312-cann9.1.0-$device-$arch.zip"
        unzip 'sgl-kernel-npu-*.zip'
        sha256sum *.zip *.whl > "$project/kernels.sha256"
        uv pip install --no-deps torch_memory_saver*.whl sgl_kernel_npu*.whl deep_ep*.whl
        cd "$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
        ln -s deep_ep/deep_ep_cpp*.so .
    )
    rm -rf sgl-kernel-npu
fi
uv pip install --no-build-isolation --no-deps -e MindSpeed-Bridge -e Megatron-Bridge

{
    python --version
    uv --version
    echo "architecture=$arch"
    for key in CANN_IMAGE SOC_VERSION TRAINING_EXTRA ROLLOUT_EXTRA MAX_JOBS SGLANG_KERNEL_NPU_TAG \
               VLLM_TARGET_DEVICE COMPILE_CUSTOM_KERNELS MINDSPEED_BUILD_CATLASS; do
        if [[ -n ${!key} ]]; then echo "$key=${!key}"; fi
    done
} > "$project/build.txt"
