#!/usr/bin/env bash
# Prepare only the projects that need source changes before uv reads their metadata.
set -euo pipefail
cd "$(dirname "$0")"

checkout() {
    local dir="sources/$1" url=$2 ref=$3
    if [[ ! -d $dir/.git ]] || [[ $(git -C "$dir" rev-parse HEAD) != "$ref" ]]; then
        git init -q "$dir"
        git -C "$dir" fetch --quiet --depth=1 "$url" "$ref"
        git -C "$dir" checkout -q --detach FETCH_HEAD
    fi
    local sha
    sha=$(git -C "$dir" rev-parse HEAD)
    echo "$1 $url $sha"
}

# A path in uv.lock does not identify a commit. Replay the exported revisions
# when present, otherwise resolve the upstream refs once for the whole matrix.
if [[ -f sources.lock ]]; then
    while read -r name url sha; do
        checkout "$name" "$url" "$sha"
    done < sources.lock > sources.lock.tmp
    diff -u sources.lock sources.lock.tmp
else
    checkout sglang https://github.com/sgl-project/sglang.git v1.0.0 > sources.lock.tmp
    checkout mindspeed-0180 https://gitcode.com/Ascend/MindSpeed.git core_r0.18.0 >> sources.lock.tmp
fi
mv sources.lock.tmp sources.lock

cp sources/sglang/python/pyproject{_npu,}.toml
# SGLang's triton-ascend post2 requires NumPy 1.26.4. Keep every other
# MindSpeed requirement, including the unmodified vLLM-side branch.
sed -i 's/^numpy<=1\.26\.0[[:space:]]*$/numpy<2/' sources/mindspeed-0180/requirements.txt
