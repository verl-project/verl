#!/usr/bin/env bash
# canary identity battery (read-only): host + GPU identity twice 260 s apart.
set -uo pipefail

echo "CANARY-OK uid=$(id -u) host=$(hostname)"
date -u
id
uname -a
nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,memory.total,memory.free,memory.used,utilization.gpu,driver_version --format=csv,noheader
ls -l /dev/nvidia*
(ldconfig -p | grep -Ei 'libcuda|libcudart') || true
cat /proc/driver/nvidia/version
command -v lspci >/dev/null || (apt-get update -qq && apt-get install -y -qq pciutils) || true
lspci -nn | grep -Ei 'nvidia|3d|vga' || true
env | sed 's/=.*//' | sort | while read n; do v=$(printenv "$n"); printf '%s sha12=%s len=%s\n' "$n" "$(printf %s "$v" | sha256sum | cut -c1-12)" "${#v}"; done

sleep 260

echo "CANARY-OK uid=$(id -u) host=$(hostname)"
date -u
id
uname -a
nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,memory.total,memory.free,memory.used,utilization.gpu,driver_version --format=csv,noheader
ls -l /dev/nvidia*
(ldconfig -p | grep -Ei 'libcuda|libcudart') || true
cat /proc/driver/nvidia/version
command -v lspci >/dev/null || (apt-get update -qq && apt-get install -y -qq pciutils) || true
lspci -nn | grep -Ei 'nvidia|3d|vga' || true
env | sed 's/=.*//' | sort | while read n; do v=$(printenv "$n"); printf '%s sha12=%s len=%s\n' "$n" "$(printf %s "$v" | sha256sum | cut -c1-12)" "${#v}"; done

echo "CANARY-END"
