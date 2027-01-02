"""Validate the installed development image without importing NPU drivers."""

import os
import subprocess
from importlib.metadata import distributions, requires, version
from pathlib import Path

import tomllib
from packaging.requirements import Requirement

directory = Path(__file__).parent
config = tomllib.loads((directory / "pyproject.toml").read_text())
project = config["project"]
requirements = [*project["dependencies"], "verl"]
for extra in (os.environ["TRAINING_EXTRA"], os.environ["ROLLOUT_EXTRA"]):
    requirements.extend(project["optional-dependencies"][extra])
if os.environ["ROLLOUT_EXTRA"].startswith("vllm-"):
    packages = tomllib.loads((directory / "uv.lock").read_text())["package"]
    for name in ("vllm", "vllm-ascend"):
        (locked,) = [p for p in packages if p["name"] == name]
        requirements.append(f"{name}=={locked['version']}")
    backend = "vllm-ascend"
else:
    backend = "sglang"
    # Editable sources have no version field in uv.lock.
    expected = config["tool"]["uv"]["extra-build-variables"]["sglang"]["SETUPTOOLS_SCM_PRETEND_VERSION"]
    requirements.extend([f"sglang=={expected}", "sgl-kernel-npu", "torch-memory-saver", "deep-ep"])

# Check the upstream pins again after the editable and kernel installs.
requirements.extend(requires(backend) or [])

for entry in requirements:
    req = Requirement(entry)
    if req.marker and not req.marker.evaluate():
        continue
    installed = version(req.name)
    print(req.name, installed)
    if not req.specifier.contains(installed, prereleases=True):
        raise RuntimeError(f"Expected {req}, found {installed}")

for dist in distributions():
    if dist.name.lower().replace("_", "-").startswith(("nvidia-cu", "nvidia-nccl", "cuda-")):
        raise RuntimeError(f"Unexpected CUDA dependency: {dist.name}")

with (directory / "build.txt").open("a") as receipt:
    revision = subprocess.check_output(["git", "-C", "/verl", "rev-parse", "HEAD"], text=True).strip()
    print(f"VERL_REVISION={revision}", file=receipt)
# uv freeze lists the virtual environment separately from inherited CANN packages.
for filename, flags in (("installed.txt", []), ("system.txt", ["--system"])):
    with (directory / filename).open("w") as inventory:
        subprocess.run(["uv", "pip", "freeze", *flags], stdout=inventory, check=True)
# The two Bridges, OpenCV and verl declare incompatible requirements.
# Preserve the complete diagnostic alongside the effective inventory.
with (directory / "pip-check.txt").open("w") as report:
    subprocess.run(["uv", "pip", "check"], stdout=report, stderr=subprocess.STDOUT, check=False)
print((directory / "pip-check.txt").read_text())
