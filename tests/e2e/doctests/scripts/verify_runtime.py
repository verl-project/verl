#!/usr/bin/env python3
# Runtime checks shared by the installation and Quick Start workers.

#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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


"""Check Ascend doctest prerequisites and Quick Start training results."""

import argparse
import importlib
import math
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def fail(message: str) -> None:
    """Print one failure message to stderr."""
    print(f"verify_runtime: {message}", file=sys.stderr)


def check_input_file(path_text: str, label: str) -> bool:
    """Require each supplied input path to be a nonempty file."""
    if not path_text:
        return True
    path = Path(path_text)
    if not path.is_file():
        fail(f"{label} not found: {path_text}")
        return False
    if path.stat().st_size == 0:
        fail(f"{label} is empty: {path_text}")
        return False
    return True


def check_model_dir(model_path: str) -> bool:
    """Require a supplied model directory to contain config.json."""
    if not model_path:
        return True
    if not Path(model_path, "config.json").is_file():
        fail(f"model config.json not found under: {model_path}")
        return False
    return True


def npu_device_count(failures: list[str]) -> int:
    """Return the visible NPU count, recording import or device-query failures."""
    try:
        import torch

        importlib.import_module("torch_npu")  # Register the NPU extension before querying devices.
    except Exception as error:
        message = f"cannot import torch/torch_npu for device check: {error}"
        failures.append(message)
        fail(message)
        return -1
    try:
        return torch.npu.device_count()
    except Exception as error:
        message = f"cannot query NPU devices: {error}"
        failures.append(message)
        fail(message)
        return -1


def check_imports(backend: str = "") -> bool:
    """Require an installed verl distribution and report core and backend package versions."""
    print(f"Python: {sys.version.split()[0]}")
    ok = True
    modules = ["verl", "torch", "torch_npu"]
    if backend == "vllm":
        modules.extend(("vllm", "vllm_ascend"))
    elif backend == "sglang":
        modules.append("sglang")
    for module in modules:
        try:
            imported = importlib.import_module(module)
            try:
                installed = version(module.replace("_", "-"))
            except PackageNotFoundError:
                installed = None
            if module == "verl":
                if not getattr(imported, "__file__", None):
                    raise ImportError("resolved to a namespace package without __file__")
                if not installed:
                    raise ValueError("missing version in installed distribution metadata")
            elif not installed:
                installed = getattr(imported, "__version__", "unknown (no package metadata)")
            print(f"{module}: {installed}")
        except Exception as error:
            fail(f"cannot verify {module}: {error}")
            ok = False
    return ok


def check_training_log(path: Path) -> bool:
    """Require a completed GRPO step and finite policy-gradient loss."""
    last_metrics = None
    try:
        with path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                # Ray can add a colored worker prefix to the console logger's metrics.
                line = re.sub(r"\x1b\[[0-9;]*m", "", line)
                metrics = re.search(r"\bstep:([1-9]\d*) - (?:.*? - )?actor/pg_loss:(\S*)", line)
                if metrics is None:
                    continue
                step, loss = metrics.groups()
                # NumPy 2 includes the scalar dtype in its representation.
                if scalar := re.fullmatch(r"np\.float\d+\((.*)\)", loss):
                    loss = scalar[1]
                try:
                    finite = math.isfinite(float(loss))
                except ValueError:
                    finite = False
                if not finite:
                    fail(f"GRPO step {step} has invalid actor/pg_loss: {loss!r}")
                    return False
                last_metrics = step, loss
    except OSError as error:
        fail(f"cannot read training log: {error}")
        return False
    if last_metrics is None:
        fail("no completed GRPO step with actor/pg_loss in the training log")
        return False
    step, loss = last_metrics
    print(f"Verified GRPO step {step}: actor/pg_loss={loss}")
    return True


def parse_args() -> argparse.Namespace:
    """Parse the optional runtime checks requested by the caller."""
    parser = argparse.ArgumentParser(description="Verify Ascend doctest runtime inputs and training results.")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--train-file", default="")
    parser.add_argument("--test-file", default="")
    parser.add_argument("--min-devices", type=int, default=0)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--backend", choices=("vllm", "sglang"), default="")
    parser.add_argument("--training-log", type=Path)
    args = parser.parse_args()
    if args.min_devices < 0:
        parser.error("--min-devices must be nonnegative")
    if args.backend and not args.check_imports:
        parser.error("--backend requires --check-imports")
    return args


def main() -> int:
    """Run the requested checks and return a nonzero status on any failure."""
    args = parse_args()
    ok = True
    ok &= check_model_dir(args.model_path)
    ok &= check_input_file(args.train_file, "train file")
    ok &= check_input_file(args.test_file, "test file")
    if args.check_imports:
        ok &= check_imports(args.backend)
    if args.training_log is not None:
        ok &= check_training_log(args.training_log)
    if args.min_devices > 0:
        failures: list[str] = []
        count = npu_device_count(failures)
        if count >= 0 and count < args.min_devices:
            message = f"requires at least {args.min_devices} NPU device(s), found {count}"
            failures.append(message)
            fail(message)
        ok &= not failures
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
