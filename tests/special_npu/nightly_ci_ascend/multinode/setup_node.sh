#!/usr/bin/env bash
set -euxo pipefail

cache_repo=${1:?missing shared checkout path}
work_repo=${2:?missing local checkout path}
role=${3:?missing node role}

if [[ "$role" == worker ]]; then
    cat "/usr/local/Ascend/ascend-toolkit/latest/$(uname -i)-linux/ascend_toolkit_install.info"
    npu-smi info
fi

test -d "$cache_repo"
rm -rf -- "$work_repo"
mkdir -p -- "$work_repo"
cp -a -- "$cache_repo/." "$work_repo/"
cd "$work_repo"

# GLM's packed DSA indexer must rotate the leading Q/K channels.
# Remove when the image includes the fix for https://gitcode.com/Ascend/MindSpeed-Bridge/issues/197
if [[ "${VERL_CI_PATCH_GLM52_TND_ROPE:-0}" == 1 ]]; then
    patch_file="$PWD/tests/special_npu/nightly_ci_ascend/glm52_tnd_rope.patch"
    if git -C /MindSpeed-Bridge apply --reverse --check "$patch_file" 2>/dev/null; then
        echo "MindSpeed-Bridge already has the GLM TND RoPE fix"
    else
        git -C /MindSpeed-Bridge apply "$patch_file"
    fi
fi

python -m pip list
python -m pip install --no-deps -e "$work_repo"
python -m pip list

if [[ "$role" == worker ]]; then
    test -r /root/.cache/modelscope/hub/datasets/lxb007981/GLM-5___2-top16-DAPO-17k-Tuned/dapo-math-17k-8k.verl.jsonl
fi
