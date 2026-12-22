#!/usr/bin/env bash
set -euo pipefail

tag=$1
digest_dir=$2
sources=()
for file in "$digest_dir"/*; do
    # Each architecture uploads an empty <variant>-<sha256> file.
    digest=${file##*-}
    if [[ ! $digest =~ ^[0-9a-f]{64}$ ]]; then
        echo "Invalid digest file: $file" >&2
        exit 1
    fi
    sources+=("$QUAY_TEMP_REPO@sha256:$digest")
done

# Use a separate index so only the nightly tag expires.
day=$(TZ=Asia/Singapore date +%Y%m%d)
nightly="nightly-$day-${tag#latest-}"
nightly_status=0
docker buildx imagetools create \
    --annotation "index:quay.expires-after=30d" \
    --annotation "index:io.github.verl-project.verl.workflow-revision=$GITHUB_WORKFLOW_SHA" \
    -t "$QUAY_REPO:$nightly" "${sources[@]}" || nightly_status=$?

# Push the regular tag last for Quay's newest-first view, even if the nightly push failed.
docker buildx imagetools create -t "$QUAY_REPO:$tag" "${sources[@]}"
exit "$nightly_status"
