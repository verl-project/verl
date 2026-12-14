"""Assemble the Qwen4 alignment runtime outside the four source checkouts."""

import argparse
import ast
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

REPOSITORIES = {
    "vllm": "vllm",
    "vllm_ascend": "vllm-ascend",
    "fsdp_turbo": "FSDPTurbo",
    "verl": "verl",
}


def stage_package(repo: Path, package: str, destination: Path) -> None:
    """Extract only the pinned package, then apply its source changes."""
    recipe = repo / "tools" / "qwen4_alignment"
    revision = (recipe / "revision").read_text().strip()
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"Invalid runtime revision for {package}")
    git = ["git", "-C", str(repo)]
    if subprocess.run([*git, "cat-file", "-e", revision], stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*git, "fetch", "--depth=1", "origin", revision], check=True)
    archive = destination / f"{package}.tar"
    subprocess.run(
        [*git, "archive", "--format=tar", f"--output={archive}", revision, package],
        check=True,
    )
    with tarfile.open(archive) as files:
        files.extractall(destination, filter="data")
    archive.unlink()
    patch = recipe / "runtime.patch"
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=destination, check=True)
    subprocess.run(["git", "apply", str(patch)], cwd=destination, check=True)
    for helper in (recipe / "python").glob("q4_*.py"):
        if (destination / helper.name).exists():
            raise ValueError(f"Duplicate helper {helper.name}")
        shutil.copy2(helper, destination)


def copy_extensions(package: str, destination: Path) -> None:
    """Reuse matching installed libraries, never a binary from the recipe."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.origin:
        raise RuntimeError(f"Install the matching {package} build first")
    root = Path(spec.origin).parent
    for item in root.iterdir():
        if item.name.endswith(".so") or item.name in {"_version.py", "_cann_ops_custom"}:
            target = destination / package / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True, symlinks=True)
            else:
                shutil.copy2(item, target)


def check_imports(stage: Path) -> None:
    """Check every recipe module and the patched files before starting workers."""
    for path in stage.rglob("*.py"):
        if not path.name.startswith("q4_") and b"q4_" not in path.read_bytes():
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                if (
                    name.startswith("q4_")
                    and name != "q4_textgr_chunks"
                    and not (stage / f"{name}.py").is_file()
                ):
                    raise ImportError(f"{path} needs {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkouts", type=Path, help="Parent directory of the four recipe checkouts"
    )
    parser.add_argument("output", type=Path, help="New directory outside the source trees")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check sources without loading any accelerator dependencies",
    )
    args = parser.parse_args()
    root, output = args.checkouts.resolve(), args.output.resolve()
    if output.exists() or any(output.is_relative_to(root / name) for name in REPOSITORIES.values()):
        parser.error("Select an unused output path outside the four checkouts")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "runtime"
        stage.mkdir()
        for package, name in REPOSITORIES.items():
            stage_package(root / name, package, stage)
        check_imports(stage)
        if args.check_only:
            print("All four patches and helper imports checked")
            return
        for package in ("vllm", "vllm_ascend"):
            copy_extensions(package, stage)
        builder = root / "vllm-ascend" / "tools" / "qwen4_alignment" / "build_textgr.py"
        subprocess.run([sys.executable, str(builder), str(stage)], check=True)
        if not list(stage.glob("q4_textgr_chunks*.so")):
            raise RuntimeError("The TextGatedResidual extension was not built")
        stage.rename(output)
    print(f"Prepared {output}")


if __name__ == "__main__":
    main()
