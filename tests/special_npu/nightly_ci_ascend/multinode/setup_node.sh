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

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv pip list --system
uv pip install --system --no-deps -e "$work_repo"
uv pip list --system

if [[ "$role" == worker ]]; then
    test -r /root/.cache/modelscope/hub/datasets/lxb007981/GLM-5___2-top16-DAPO-17k-Tuned/dapo-math-17k-8k.verl.jsonl
fi
