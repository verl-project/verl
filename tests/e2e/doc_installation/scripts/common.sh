#!/bin/bash
log_info() { printf '\033[96mInfo: %s\033[0m\n' "$*"; }
die() {
  printf '\033[31mError: %s\033[0m\n' "$*" >&2
  exit 1
}
function require_command() {
  command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}
DOC_E2E_PYTHON="${DOC_E2E_PYTHON:-python3}"
VERIFY_RUNTIME_PATH="${DOC_E2E_DIR}/scripts/verify_runtime.py"
function doc_commands() {
  "${DOC_E2E_PYTHON}" "${DOC_E2E_DIR}/scripts/doc_commands.py" "$@"
}
function run_shell_block() {
  local block
  block="$(doc_commands extract --runtime "$1")" || return $?
  set +u
  source /dev/stdin <<<"${block}"
  set -u
}
function check_shell_block() {
  local block
  block="$(doc_commands extract "$1")" || return $?
  bash -n <<<"${block}"
}
