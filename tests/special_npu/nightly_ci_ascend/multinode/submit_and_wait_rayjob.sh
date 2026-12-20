#!/usr/bin/env bash
# Usage: bash submit_and_wait_rayjob.sh NAME_SUFFIX SCRIPT [ARGS_JSON [ENV_JSON [PATCH_FILE]]]
set -euo pipefail

name_suffix="$1"
script="$2"
args_json="${3:-}"
env_json="${4:-}"
patch_file="${5:-}"

if [[ -z "${args_json}" ]]; then
    args_json='[]'
fi

if [[ -z "${env_json}" ]]; then
    env_json='{}'
fi

template_patches_json='[]'
if [[ -n "${patch_file}" ]]; then
    template_patches_json="$(cat -- "${patch_file}")"
fi

: "${SUBMITTER_URL:?SUBMITTER_URL is required}"
: "${IMAGE:?IMAGE is required}"
: "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
: "${GITHUB_SHA:?GITHUB_SHA is required}"
: "${GITHUB_REF_NAME:?GITHUB_REF_NAME is required}"
: "${GITHUB_RUN_ID:?GITHUB_RUN_ID is required}"

github_run_attempt="${GITHUB_RUN_ATTEMPT:-1}"
worker_replicas="${WORKER_REPLICAS:-2}"

echo "========== Validate local JSON inputs =========="
echo "args_json=${args_json}"
echo "env_json=${env_json}"
echo "template_patches_json=${template_patches_json}"
echo "worker_replicas=${worker_replicas}"

args_json_compact="$(printf '%s' "${args_json}" | jq -c 'if type == "array" then . else error("args must be a JSON array") end')"
env_json_compact="$(printf '%s' "${env_json}" | jq -c 'if type == "object" then . else error("env must be a JSON object") end')"
template_patches_json_compact="$(printf '%s' "${template_patches_json}" | jq -c 'if type == "array" then . else error("template_patches must be a JSON array") end')"

payload="$(jq -n \
    --arg repository "${GITHUB_REPOSITORY}" \
    --arg commit_sha "${GITHUB_SHA}" \
    --arg branch "${GITHUB_REF_NAME}" \
    --arg github_run_id "${GITHUB_RUN_ID}" \
    --arg github_run_attempt "${github_run_attempt}" \
    --arg image "${IMAGE}" \
    --arg name_suffix "${name_suffix}" \
    --arg script "${script}" \
    --argjson args "${args_json_compact}" \
    --argjson env "${env_json_compact}" \
    --argjson template_patches "${template_patches_json_compact}" \
    --arg worker_replicas "${worker_replicas}" \
    '$ARGS.named | .worker_replicas |= tonumber')"

echo "========== Submit RayJob payload =========="
echo "${payload}" | jq .

response_file="$(mktemp)"
trap 'rm -f "${response_file}"' EXIT
http_code="$(curl -sS -o "${response_file}" -w "%{http_code}" -X POST "${SUBMITTER_URL}/api/v1/rayjobs" \
    -H "Content-Type: application/json" \
    -d "${payload}")"
response="$(cat "${response_file}")"

echo "========== Submitter response =========="
echo "http_code=${http_code}"
echo "${response}"

if ! printf '%s' "${response}" | jq . >/dev/null 2>&1; then
    echo "Submitter response is not valid JSON."
    printf '%s\n' "${response}"
    exit 1
fi

echo "${response}" | jq .

if [[ "${http_code}" -lt 200 || "${http_code}" -ge 300 ]]; then
    echo "Submitter returned non-2xx status: ${http_code}"
    exit 1
fi

job_id="$(echo "${response}" | jq -r '.job_id // empty')"
if [[ -z "${job_id}" || "${job_id}" == "null" ]]; then
    echo "Failed to parse job_id from submitter response."
    exit 1
fi

final_status=""
while IFS= read -r event; do
    [[ -z "${event}" ]] && continue
    if ! printf '%s' "${event}" | jq . >/dev/null 2>&1; then
        echo "[watch raw] ${event}"
        continue
    fi

    type="$(printf '%s' "${event}" | jq -r '.type // empty')"
    case "${type}" in
        log)
            printf '%s' "${event}" | jq -r '.line // ""'
            ;;
        status)
            status="$(printf '%s' "${event}" | jq -r '.status // "UNKNOWN"')"
            message="$(printf '%s' "${event}" | jq -r '.message // ""')"
            rayjob_status="$(printf '%s' "${event}" | jq -r '.rayjob_status // ""')"
            deployment_status="$(printf '%s' "${event}" | jq -r '.job_deployment_status // ""')"
            echo "[rayjob status] status=${status} rayjob_status=${rayjob_status} deployment_status=${deployment_status} ${message}"
            ;;
        final)
            status="$(printf '%s' "${event}" | jq -r '.status // "UNKNOWN"')"
            message="$(printf '%s' "${event}" | jq -r '.message // ""')"
            echo "[rayjob final] ${status} ${message}"
            final_status="${status}"
            ;;
        error)
            message="$(printf '%s' "${event}" | jq -r '.message // ""')"
            echo "[rayjob error] ${message}"
            ;;
        *)
            echo "${event}"
            ;;
    esac
done < <(
    curl -N -sS \
        --retry 5 \
        --retry-delay 10 \
        --retry-all-errors \
        "${SUBMITTER_URL}/api/v1/rayjobs/${job_id}/watch?format=ndjson"
)

case "${final_status}" in
    SUCCEEDED) exit 0 ;;
    FAILED|TIMEOUT|NOT_FOUND) exit 1 ;;
    *) echo "Watch ended without successful final status."; exit 1 ;;
esac
