# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare vLLM-Ascend and check Kimi-K3 training kernels in the Ray pods."""

import ctypes
import hashlib
import importlib.metadata
import importlib.util
import inspect
import os
import platform
import socket
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def training_workers(nodes, available, expected, per_node):
    """Only count workers that can host the trainer's CPU + NPU bundles."""
    workers = []
    for node in nodes:
        resources = node["Resources"]
        if not node["Alive"] or resources.get("node:__internal_head__") or not resources.get("CPU"):
            continue
        total = resources.get("NPU", 0)
        if not total:
            continue
        free = available.get(node["NodeID"], {}).get("NPU", 0)
        print(f"Ray worker {node['NodeManagerAddress']}: NPU={total}, free NPU={free}", flush=True)
        workers.append((node["NodeID"], total, free))
    if len(workers) != expected:
        raise RuntimeError(f"Expected {expected} training workers, got {len(workers)}")
    if any(total != per_node or free != per_node for _, total, free in workers):
        raise RuntimeError(f"Expected {per_node} NPUs per worker, all free. Got (node, total, free): {workers}")
    return [node_id for node_id, _, _ in workers]


def split_patches(patch):
    """The recipe uses format-patch. Later commits modify files added earlier."""
    stats = subprocess.check_output(["git", "apply", "--numstat", "-z", patch])
    paths = [record.split(b"\t", 2)[-1] for record in stats.split(b"\0") if record]
    if not any(path.startswith(b"vllm_ascend/") for path in paths):
        raise RuntimeError(f"No vllm_ascend changes in {patch}")
    for path in paths:
        if not path.startswith(b"tests/") and not (path.startswith(b"vllm_ascend/") and path.endswith(b".py")):
            raise RuntimeError(f"Only Python changes are supported with the image's prebuilt ops: {path!r}")
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(["git", "mailsplit", f"-o{directory}", patch], check=True, stdout=subprocess.DEVNULL)
        return [mail.read_bytes() for mail in sorted(Path(directory).iterdir())]


def log_worker_versions(library):
    """Report the training pod's packages and host mounts separately from the CI runner."""
    versions = {}
    for name in (
        "torch",
        "torch-npu",
        "transformers",
        "triton",
        "triton-ascend",
        "flash-linear-attention-npu-a3",
        "ray",
        "vllm",
        "vllm-ascend",
        "mindspeed",
        "mindspeed-ops",
        "transferqueue",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    for name in ("driver", "firmware"):
        try:
            lines = Path(f"/usr/local/Ascend/{name}/version.info").read_text().splitlines()
            versions[name] = next(
                (line.removeprefix("Version=") for line in lines if line.startswith("Version=")), "unknown"
            )
        except OSError:
            versions[name] = "unknown"
    versions["CANN"] = Path(os.getenv("ASCEND_CANN_HOME", "/usr/local/Ascend/ascend-toolkit/latest")).resolve().name
    print(f"{socket.gethostname()}: Python {platform.python_version()}, {versions}", flush=True)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    print(f"{socket.gethostname()}: {library.name} SHA256={digest}", flush=True)


def check_ascendc_backward():
    """Exercise the fused KDA backward before loading the model, including the failing 96-head shape."""
    import torch
    from fsdp_turbo.ops.npu import chunk_kda_ascendc as kda

    host = socket.gethostname()
    print(f"{host}: fla_npu chunk_kda_bwd{inspect.signature(kda.ascendc_chunk_kda_bwd)}", flush=True)
    torch.npu.set_device(0)
    torch.manual_seed(123)
    for length, heads, packed in ((561, 96, False), (128, 8, True)):
        shape = (1, length, heads, 128)
        print(f"{host}: checking AscendC KDA backward {shape}, packed={packed}", flush=True)
        tensors = [torch.randn(shape, dtype=torch.bfloat16) for _ in range(4)]
        tensors[3] = tensors[3] * 0.15 - 2.0
        tensors.extend([torch.randn(shape[:-1]), torch.randn(heads) * 0.1, torch.randn(heads * 128) * 0.1])
        inputs = [tensor.to("npu").requires_grad_() for tensor in tensors]
        cu = torch.tensor([0, length // 2, length], device="npu", dtype=torch.int32) if packed else None
        out, _ = kda.chunk_kda_ascendc(
            *inputs[:5],
            A_log=inputs[5],
            dt_bias=inputs[6],
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=-5.0,
            cu_seqlens=cu,
            disable_recompute=True,
        )
        if not out.grad_fn.use_fused_kda_bwd:
            raise RuntimeError(f"{host}: KDA probe did not select the fused AscendC backward")
        grads = torch.autograd.grad(out, inputs, torch.randn_like(out))
        for value, expected in zip((out, *grads), (inputs[0], *inputs), strict=True):
            if value.shape != expected.shape or value.dtype != expected.dtype or not torch.isfinite(value).all().item():
                raise RuntimeError(f"{host}: invalid KDA output or gradient for {shape}, packed={packed}")
    print(f"{host}: AscendC KDA forward and backward passed", flush=True)


def check_kda_backend():
    """Check the backend FSDPTurbo actually selects, including its optional imports."""
    import triton_ascend_kernels
    from fsdp_turbo.ops.npu.chunk_kda import _CHUNK_KDA_BACKEND

    host = socket.gethostname()
    source = Path(triton_ascend_kernels.__file__).resolve()
    expected = Path(os.environ["KIMI_BACKEND_ROOT"]) / ".runtime-site" / "triton_ascend_kernels"
    print(f"{host}: KDA backend={_CHUNK_KDA_BACKEND}, triton_ascend_kernels={source}", flush=True)
    if source.parent != expected.resolve():
        raise RuntimeError(f"{host}: expected Triton kernels in {expected}, got {source}")
    if _CHUNK_KDA_BACKEND not in {"ascendc", "triton"}:
        raise RuntimeError(f"{host}: Kimi-K3 needs accelerated KDA, got {_CHUNK_KDA_BACKEND}")
    return _CHUNK_KDA_BACKEND


def prepare_node(root, archive, patches, *, worker):
    """Combine the pinned Python packages with this pod's native Ascend libraries."""
    host = socket.gethostname()
    spec = importlib.util.find_spec("vllm_ascend")
    if not spec or not spec.origin:
        raise RuntimeError(f"Missing vllm_ascend in the image on {host}")
    source = Path(spec.origin).resolve().parent
    package = root / "vllm_ascend"
    arch = platform.machine()
    print(f"{host}: arch={arch}, sources={archive}, image libraries={source}, local packages={root}", flush=True)
    root.mkdir(mode=0o700, exist_ok=True)
    # Each pod has its own /tmp. A local Ray test may share the driver's /tmp.
    if not package.exists():
        with tarfile.open(archive) as sources:
            sources.extractall(root, filter="data")
        for patch in patches:
            subprocess.run(["git", "apply", "--include=vllm_ascend/*.py"], cwd=root, input=patch, check=True)
        # Keep _version.py and the plugin entry points from the pinned sources.
        for path in source.iterdir():
            if path.name in {"_cann_ops_custom", "_build_info.py", "lib"} or ".so" in path.suffixes:
                (package / path.name).symlink_to(path, target_is_directory=path.is_dir())

    for name in ("vllm", "vllm_ascend"):
        if not (root / name / "_version.py").is_file() or not (root / f"{name}.egg-info/PKG-INFO").is_file():
            raise RuntimeError(f"{host}: incomplete pinned {name} package in {root}")

    if worker:
        library = package / "_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
        print(f"{host}: checking {library} -> {library.resolve()}", flush=True)
        with library.open("rb") as stream:
            header = stream.read(20)
        # ELF64, little-endian, e_machine == EM_AARCH64.
        machine = int.from_bytes(header[18:20], "little")
        if arch != "aarch64" or header[:6] != b"\x7fELF\x02\x01" or machine != 183:
            raise RuntimeError(f"{host}: expected AArch64, got CPU={arch}, ELF e_machine={machine} for {library}")
        ops = ctypes.CDLL(str(library), mode=os.RTLD_LAZY)
        for symbol in ("aclnnAttnResFwd", "aclnnAttnResFwdGetWorkspaceSize"):
            getattr(ops, symbol)
        print(f"{host}: AArch64 AttnResFwd symbols resolved", flush=True)
        log_worker_versions(library)
        if check_kda_backend() == "ascendc":
            check_ascendc_backward()

    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main():
    """Run once on the driver and once on each distinct training worker."""
    if sys.argv[1:2] == ["--check-image"]:
        with tempfile.TemporaryDirectory() as root:
            patch = Path(sys.argv[2])
            prepare_node(Path(root), patch.with_name("vllm-sources.tar"), split_patches(patch), worker=False)
        return

    import ray
    from ray._private.state import available_resources_per_node
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")
    try:
        workers = training_workers(
            ray.nodes(), available_resources_per_node(), int(os.environ["NNODES"]), int(os.environ["NPUS_PER_NODE"])
        )
        patch = os.environ.get("KIMI_VLLM_ASCEND_PATCH")
        if not patch:
            return  # Local launches may already have a patched installation.
        root = Path(sys.argv[1])
        archive = Path(patch).with_name("vllm-sources.tar")
        patches = split_patches(patch)
        expected = prepare_node(root, archive, patches, worker=False)
        backend = Path(os.environ["KIMI_BACKEND_ROOT"])
        paths = [str(backend / ".runtime-site"), str(backend / "FSDPTurbo")]
        if os.environ.get("PYTHONPATH"):
            paths.append(os.environ["PYTHONPATH"])
        env_vars = {
            key: os.environ[key]
            for key in ("LD_LIBRARY_PATH", "KIMI_BACKEND_ROOT", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR")
            if key in os.environ
        }
        env_vars["PYTHONPATH"] = os.pathsep.join(paths)
        # Run one probe per idle node and release its NPU context before training.
        prepare = ray.remote(
            num_cpus=1,
            resources={"NPU": 1},
            max_calls=1,
            max_retries=0,
            runtime_env={"env_vars": env_vars},
        )(prepare_node)
        tasks = [
            prepare.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)).remote(
                root, archive, patches, worker=True
            )
            for node_id in workers
        ]
        digests = dict(zip(workers, ray.get(tasks, timeout=300), strict=True))
        print(f"vLLM and vLLM-Ascend Python SHA256: driver={expected}, workers={digests}", flush=True)
        if any(value != expected for value in digests.values()):
            raise RuntimeError("vLLM or patched vLLM-Ascend Python sources differ across Ray pods")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
