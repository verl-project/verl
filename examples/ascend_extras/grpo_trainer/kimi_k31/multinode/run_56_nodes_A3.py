# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Generate the relocated full93/top32 two-node config, verify imports, or run PPO."""

import argparse
import importlib
import json
import os
import pathlib
import sys

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["config", "preflight", "train"])
a = p.parse_args()
e = os.environ
root = pathlib.Path(e["KIMI_PROJECT_ROOT"])
tree = pathlib.Path(e["KIMI_BACKEND_ROOT"])
run = pathlib.Path(e["KIMI_RUN_DIR"])
world = int(e["NNODES"]) * int(e["NPUS_PER_NODE"])
tp = int(e.get("ROLLOUT_TP", "16"))
ep = int(e.get("TURBO_EP_SIZE", "16"))
if world % tp or world % ep:
    raise SystemExit("world size must be divisible by rollout TP and EP")
# Replay scalar algorithm/kernel settings; runtime paths come from the current image.
snapshot = json.loads((root / "scripts/configs/full93_top32_2n_env.json").read_text())
for k, v in snapshot.items():
    if "/" not in v and k not in {
        "RAY_ADDRESS",
        "ASCEND_RT_VISIBLE_DEVICES",
        "GLOO_SOCKET_IFNAME",
        "HCCL_SOCKET_IFNAME",
        "KIMI_HEAD_IP",
        "VERL_EXPERIMENT_NAME",
    }:
        e.setdefault(k, v)
monitor_path = str(root / "scripts/monitoring")
sys.path.insert(0, monitor_path)
e["KIMI_MONITOR_DIR"] = str(run / "monitoring")
e["KIMI_MONITOR_INTERVAL"] = e.get("KIMI_MONITOR_INTERVAL", "2")
paths = [
    ".python_deps/modelopt-0.46.0",
    ".runtime-site-cann920",
    "verl",
    "vllm",
    "vllm-ascend",
    "FSDPTurbo",
    "FSDPTurbo/examples",
]
sys.path[:0] = [str(tree / x) for x in paths]
e["PYTHONPATH"] = ":".join([str(tree / x) for x in paths] + [monitor_path, e.get("PYTHONPATH", "")])
e["FSDP_TURBO_ROOT"] = str(tree / "FSDPTurbo")
e["VLLM_ASCEND_PATH"] = str(tree / "vllm-ascend")
# Reuse compiled extensions within this code-tree series, independently of run ID.
e["TORCH_EXTENSIONS_DIR"] = str(root / "cache" / "torch_extensions" / tree.name / "torch210_py312_cann920_v1")
pathlib.Path(e["TORCH_EXTENSIONS_DIR"]).mkdir(parents=True, exist_ok=True)
for k, v in {
    "HF_HOME": "cache/hf",
    "XDG_CACHE_HOME": "cache/xdg",
    "KIMI_MEMORY_PROBE_DIR": "memory_probe",
    "VERL_TRAINING_LOG_DIR": ".",
}.items():
    e[k] = str(run / v)
cfg = json.loads((root / "scripts/configs/full93_top32_2n_reference.json").read_text())


def relocate(x):
    if isinstance(x, dict):
        return {k: relocate(v) for k, v in x.items()}
    if isinstance(x, list):
        return [relocate(v) for v in x]
    if isinstance(x, str):
        return x.replace("/mnt/share/w00998236/kimik3.1/experiments/longrun_20261121/phase1_lora20", str(run)).replace(
            "/mnt/share/w00998236", str(root.parent)
        )
    return x


cfg = relocate(cfg)
cfg["actor_rollout_ref"]["model"]["path"] = e["MODEL_PATH"]
cfg["data"]["train_files"] = e["KIMI_DATASET"]
cfg["data"]["val_files"] = e.get("KIMI_VAL_DATASET", e["KIMI_DATASET"])
for role in ["actor", "ref"]:
    d = cfg["actor_rollout_ref"][role]["fsdp_config"]["turbo_config"]["distributed"]
    d["fully_shard_parallel_size"] = world
    d["expert_parallel_size"] = ep
    d["expert_fully_shard_parallel_size"] = world // ep
r = cfg["actor_rollout_ref"]["rollout"]
r["tensor_model_parallel_size"] = tp
r["data_parallel_size"] = world // tp
r["expert_parallel_size"] = world
cfg["trainer"].update(
    nnodes=int(e["NNODES"]),
    n_gpus_per_node=int(e["NPUS_PER_NODE"]),
    experiment_name=run.name,
    total_training_steps=int(e.get("VERL_TOTAL_TRAINING_STEPS", "100")),
    default_local_dir=str(run / "checkpoints"),
    rollout_data_dir=None,
    resume_mode="disable",
    resume_from_path="",
)
cfg["trainer"]["validation_data_dir"] = None
cfg["actor_rollout_ref"]["model"]["lora_rank"] = 0
cfg["actor_rollout_ref"]["model"]["lora"]["rank"] = 0
cfg["actor_rollout_ref"]["rollout"]["prometheus"]["served_model_name"] = e["MODEL_PATH"]
cfg["actor_rollout_ref"]["rollout"]["trace"]["experiment_name"] = run.name
e.pop("VERL_ROLLOUT_DATA_DIR", None)
e["VERL_KIMI_MFU_MODEL_PATH"] = e["MODEL_PATH"]
e["VERL_EXPERIMENT_NAME"] = run.name
# Explicit, audited differences from the successful two-node config.
assert world == 448 and ep == 224 and tp == 16
ar = cfg["actor_rollout_ref"]
# Keep the 28-node DAPO training recipe; requested lengths are 1k input / 2k output.
cfg["data"] = json.loads((root / "scripts/configs/full896_28n_data.json").read_text())
cfg["data"]["train_files"] = e["KIMI_DATASET"]
cfg["data"]["val_files"] = e.get("KIMI_VAL_DATASET", e["KIMI_DATASET"])
ar["actor"]["optim"]["lr"] = 1e-5
cfg["trainer"]["project_name"] = "Kimi-K31-DAPO-FullParam"
for role in ("actor", "ref"):
    key = "ppo_max_token_len_per_gpu" if role == "actor" else "log_prob_max_token_len_per_gpu"
    ar[role][key] = 3072
r["prompt_length"] = 1024
r["response_length"] = 2048
r["max_model_len"] = 3072
r["max_num_seqs"] = 56
e["VERL_VLLM_MAX_NUM_SEQS"] = "56"
r["engine_kwargs"]["vllm"]["compilation_config"]["cudagraph_capture_sizes"] = [8, 16, 28, 56]
r["engine_kwargs"]["vllm"]["compilation_config"]["max_cudagraph_capture_size"] = 56
r["log_prob_max_token_len_per_gpu"] = 3072
e["VERL_MAX_RESPONSE_LENGTH"] = "2048"
e["VERL_PPO_MAX_TOKEN_LEN"] = "3072"
e["VERL_VLLM_MAX_MODEL_LEN"] = "3072"
e["VERL_PROJECT_NAME"] = "Kimi-K31-DAPO-FullParam"
for role in ("actor", "ref"):
    fsdp = ar[role]["fsdp_config"]
    fsdp["param_offload"] = True
    fsdp["turbo_config"]["distributed"]["ep_plan"]["enable_ep_balance"] = False
cfg["data"]["train_batch_size"] = 112
ar["actor"]["ppo_mini_batch_size"] = 112
r["engine_kwargs"]["vllm"]["kv_cache_memory_bytes"] = int(e.get("KIMI_HBM_KV_BYTES", "2147483648"))
profile = json.loads((root / "scripts/configs/full896_28n_profiling.json").read_text())
profile_on = e.get("KIMI_PROFILE_ENABLE", "1") == "1"
for role in ("actor", "ref", "rollout"):
    if profile_on:
        ar[role]["profiler"] = profile[role]
        ar[role]["profiler"]["save_path"] = str(run / "profiling")
if profile_on:
    cfg["global_profiler"] = profile["global"]
    cfg["global_profiler"]["save_path"] = str(run / "profiling")
# Avoid stale inherited settings silently selecting the historical 28-node branches.
for key, value in {
    "VERL_FSDP_TURBO_ADAMW_SWAP": "1",
    "VERL_FSDP_TURBO_ADAMW_SWAP_BUCKET": "0",
    "VERL_ADAMW_SWAP_MEM_FRACTION": "0.9",
    "VERL_ADAMW_SWAP_PARAM_PREFETCH": "0",
    "VERL_ADAMW_SWAP_BUCKET_MIB": "512",
    "VERL_ADAMW_SWAP_RESERVE_MIB": "8192",
    "VERL_ADAMW_SWAP_BUCKET_LOG": "0",
    "KIMI_WS_HOST_STAGING": "0",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "VLLM_RPC_BASE_PATH": "/tmp",
    "VERL_VLLM_SLEEP_LEVEL": "2",
}.items():
    e[key] = value
assert cfg["data"]["train_batch_size"] % r["data_parallel_size"] == 0
assert cfg["data"]["train_batch_size"] * r["n"] >= world

cfg["ray_kwargs"]["ray_init"]["address"] = e["RAY_ADDRESS"]
prefixes = ("PYTORCH_", "ASCEND_", "HCCL_", "GLOO_", "KIMI_", "VERL_", "VLLM_", "ATB_", "RAY_", "TORCH_")
cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"] = {
    k: v
    for k, v in e.items()
    if k.startswith(prefixes)
    or k
    in {
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "PATH",
        "SOC_VERSION",
        "CANN_HOME",
        "OMP_NUM_THREADS",
        "PYTHONHASHSEED",
        "P2P_HCCL_BUFFSIZE",
        "HF_HOME",
        "XDG_CACHE_HOME",
        "NO_PROXY",
        "no_proxy",
    }
}
cfg["ray_kwargs"]["ray_init"]["runtime_env"]["py_executable"] = sys.executable
run.mkdir(parents=True, exist_ok=True)
(run / ("effective_config_rank" + (e.get("NODE_RANK") or "preview") + ".json")).write_text(
    json.dumps(cfg, indent=2) + "\n"
)
print(
    "CONFIG",
    run / ("effective_config_rank" + (e.get("NODE_RANK") or "preview") + ".json"),
    "world",
    world,
    "EP",
    ep,
    "TP",
    tp,
    flush=True,
)
if a.mode == "config":
    sys.exit(0)
for m, sub in [("verl", "verl"), ("fsdp_turbo", "FSDPTurbo"), ("vllm", "vllm"), ("vllm_ascend", "vllm-ascend")]:
    mod = importlib.import_module(m)
    path = pathlib.Path(mod.__file__).resolve()
    if not path.is_relative_to((tree / sub).resolve()):
        raise RuntimeError(f"Wrong source: {m}: {path}")
    print("SOURCE_VERIFIED", m, path, flush=True)
model_cfg = json.loads((pathlib.Path(e["MODEL_PATH"]) / "config.json").read_text())
text_cfg = model_cfg.get("text_config", model_cfg)
assert text_cfg["num_hidden_layers"] == 93, "Expected all 93 layers"
assert text_cfg.get("num_experts", text_cfg.get("n_routed_experts")) == 896, "Expected 896 experts"
assert text_cfg["num_experts_per_token"] == 16, "Expected active 16 experts"
for path in [e["MODEL_PATH"], cfg["data"]["train_files"], cfg["data"]["val_files"]]:
    if not pathlib.Path(path).exists():
        raise FileNotFoundError(path)
import ctypes  # noqa: E402

ctypes.CDLL(str(pathlib.Path(e["ATB_HOME_PATH"]) / "lib/libatb.so"))
for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
    if "/Ascend/" not in line:
        continue
    if any(x in line for x in ["/cann-", "/ascend-toolkit/", "/nnal/atb/"]):
        resolved = str(pathlib.Path(line.split()[-1]).resolve())
        if "9.2.0" not in resolved:
            raise RuntimeError("Wrong CANN/ATB library loaded: " + resolved)
print("RUNTIME_VERIFIED CANN=9.2.0 ATB=9.2.0", flush=True)
if a.mode == "preflight":
    sys.exit(0)
# Fail before actor/ref construction, on every real Ray node.
import ray  # noqa: E402
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy  # noqa: E402

ray.init(address=e["RAY_ADDRESS"], runtime_env=cfg["ray_kwargs"]["ray_init"]["runtime_env"])


@ray.remote(num_cpus=0)
def ipc_worker_preflight():
    import ctypes
    import importlib
    import os
    import pathlib
    import socket

    import zmq

    tree = pathlib.Path(os.environ["KIMI_BACKEND_ROOT"]).resolve()
    for name, sub in [("verl", "verl"), ("fsdp_turbo", "FSDPTurbo"), ("vllm", "vllm"), ("vllm_ascend", "vllm-ascend")]:
        module = importlib.import_module(name)
        path = pathlib.Path(module.__file__).resolve()
        assert path.is_relative_to((tree / sub).resolve()), (name, str(path))
    from vllm.utils.network_utils import get_open_zmq_ipc_path

    endpoint = get_open_zmq_ipc_path()
    context = zmq.Context()
    sock = context.socket(zmq.REP)
    try:
        sock.bind(endpoint)
    finally:
        sock.close(linger=0)
        context.term()
        pathlib.Path(endpoint.removeprefix("ipc://")).unlink(missing_ok=True)
    atb = pathlib.Path(os.environ["ATB_HOME_PATH"]) / "lib/libatb.so"
    ctypes.CDLL(str(atb))
    for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
        if "/Ascend/" in line and any(x in line for x in ["/cann-", "/ascend-toolkit/", "/nnal/atb/"]):
            assert "9.2.0" in str(pathlib.Path(line.split()[-1]).resolve()), line
    return {
        "host": socket.gethostname(),
        "ipc": endpoint,
        "atb": str(atb),
        "optimizer_bucket": os.environ["VERL_FSDP_TURBO_ADAMW_SWAP_BUCKET"],
        "hccl": os.environ["HCCL_OP_EXPANSION_MODE"],
    }


nodes = [node for node in ray.nodes() if node["Alive"]]
assert len(nodes) == 28 and sum(n["Resources"].get("NPU", 0) for n in nodes) == 448
checks = [
    ipc_worker_preflight.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)
    ).remote()
    for node in nodes
]
reports = ray.get(checks, timeout=300)
(run / "cluster_preflight.json").write_text(json.dumps(reports, indent=2) + "\n")
print("CLUSTER_PREFLIGHT_OK nodes=28 NPUs=448 IPC/source/runtime verified", flush=True)
ray.shutdown()

from omegaconf import OmegaConf  # noqa: E402

from verl.trainer.main_ppo import main  # noqa: E402

main.__wrapped__(OmegaConf.create(cfg))
