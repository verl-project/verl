# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create a separate K3.1 HF code view, sharing the source checkpoint's weights."""

import argparse
import json
import re
import shutil
from pathlib import Path


def _k31_names(text: str) -> str:
    text = re.sub(r"kimi_k3(?!1)", "kimi_k31", text)
    return re.sub(r"KimiK3(?!1)", "KimiK31", text)


def refresh_model_code(target: Path, turbo: Path, verl: Path):
    """Copy the native K3.1 dependency and verl's DSA/replay extension into a view."""
    native = turbo / "fsdp_turbo/models/kimi/kimi_k31"
    names = (
        "configuration_kimi_k31.py",
        "modeling_kimi_linear.py",
        "modeling_kimi_k31.py",
        "moe.py",
        "kimi_k31_processor.py",
        "media_utils.py",
    )
    extensions = ("modeling_kimi_k31.py", "kimi_k31_dsa.py", "kimi_k31_r3.py", "kimi_k31_r3_utils.py")
    copies = [
        (native / name, target / ("modeling_kimi_k31_base.py" if name == "modeling_kimi_k31.py" else name))
        for name in names
    ]
    copies += [(verl / "verl/workers/engine/fsdp/models" / name, target / name) for name in extensions]
    missing = [str(source) for source, _ in copies if not source.is_file()]
    if missing:
        raise FileNotFoundError("Native K3.1 model sources are required: " + ", ".join(missing))
    for source, destination in copies:
        text = source.read_text()
        # The native K3.1 package still uses a legacy export-helper name internally.
        # Keep the isolated checkpoint code view consistently named K3.1.
        destination.write_text(_k31_names(text))


def configure_model_view(config: dict) -> dict:
    if config.get("model_type") != "kimi_k31":
        raise ValueError("Expected a native Kimi K3.1 checkpoint (model_type=kimi_k31)")
    config["architectures"] = ["KimiK31ForConditionalGeneration"]
    config["auto_map"] = {
        "AutoConfig": "configuration_kimi_k31.KimiK31Config",
        "AutoModel": "modeling_kimi_k31.KimiK31ForConditionalGeneration",
        "AutoModelForCausalLM": "modeling_kimi_k31.KimiK31ForConditionalGeneration",
    }
    return config


def prepare_view(source: Path, target: Path, turbo: Path, verl: Path):
    source, target = source.resolve(), target.resolve()
    if source == target or source in target.parents:
        raise ValueError("Model view must be separate from the source checkpoint")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite an existing model view: {target}")
    config = configure_model_view(json.loads((source / "config.json").read_text()))
    if config.get("quantization_config") or config.get("text_config", {}).get("quantization_config"):
        raise ValueError("This training example requires a non-quantized BF16 checkpoint")
    target.mkdir(parents=True)
    for item in source.iterdir():
        if not item.is_file() or item.name == "config.json":
            continue
        if item.suffix == ".py":
            if item.name == "kimi_k3_vision_processing.py":
                # Native model sources do not include this checkpoint-specific
                # image processor, which AutoImageProcessor still needs.
                (target / "kimi_k31_vision_processing.py").write_text(_k31_names(item.read_text()))
                continue
            if re.search(r"kimi_k3(?!1)", item.name):
                continue
            # Keep checkpoint-specific tokenizer code; native model sources below
            # replace the model implementation in this separate directory.
            shutil.copy2(item, target / item.name)
            continue
        if item.suffix == ".safetensors":
            (target / item.name).symlink_to(item)
        else:
            shutil.copy2(item, target / item.name)
    refresh_model_code(target, turbo, verl)
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    processor_file = target / "processor_config.json"
    processor = json.loads(processor_file.read_text()) if processor_file.exists() else {}
    processor["processor_class"] = "KimiK31Processor"
    processor["auto_map"] = {"AutoProcessor": "kimi_k31_processor.KimiK31Processor"}
    processor_file.write_text(json.dumps(processor, indent=2) + "\n")
    image_file = target / "preprocessor_config.json"
    if image_file.exists():
        image_config = json.loads(image_file.read_text())
        auto_map = image_config.get("auto_map", {})
        if "AutoProcessor" in auto_map:
            auto_map["AutoProcessor"] = "kimi_k31_processor.KimiK31Processor"
        image_ref = auto_map.get("AutoImageProcessor")
        if isinstance(image_ref, str) and image_ref.startswith("kimi_k3_vision_processing."):
            auto_map["AutoImageProcessor"] = _k31_names(image_ref)
        if isinstance(image_config.get("image_processor_type"), str):
            image_config["image_processor_type"] = _k31_names(image_config["image_processor_type"])
        image_file.write_text(json.dumps(image_config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--turbo", type=Path, required=True)
    parser.add_argument("--verl", type=Path, default=Path(__file__).resolve().parents[4])
    args = parser.parse_args()
    prepare_view(args.source, args.target, args.turbo, args.verl)
