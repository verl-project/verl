#!/usr/bin/env bash
set -euxo pipefail

CACHE_REPO=${CACHE_REPO:-/root/.cache/verl_ci/verl}
WORK_REPO=${WORK_REPO:-/verl}
EXPECTED_WORKERS=${EXPECTED_WORKERS:-2}

script_path=""
script_args=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --script-path)
            script_path="${2:?--script-path requires a value}"
            shift 2
            ;;
        *)
            script_args+=("$1")
            shift
            ;;
    esac
done

if [[ -z "${script_path}" ]]; then
    echo "--script-path is required" >&2
    exit 1
fi

if [[ ! -d "${CACHE_REPO}" ]]; then
    echo "${CACHE_REPO} does not exist" >&2
    exit 1
fi

helpers_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.local/bin:$PATH"
bash "${helpers_dir}/setup_node.sh" "${CACHE_REPO}" "${WORK_REPO}" head

cd "${WORK_REPO}"
python3 "${helpers_dir}/setup_workers.py" "${CACHE_REPO}" "${WORK_REPO}" "${EXPECTED_WORKERS}"
bash "${script_path}" "${script_args[@]}"
rm -rf "$HOME/ckpts"
