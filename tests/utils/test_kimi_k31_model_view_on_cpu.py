# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path

import pytest


def _prepare_module():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "prepare_k31_view", root / "examples/ascend_extras/grpo_trainer/kimi_k31/prepare_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, root


def test_native_k31_view_shares_weights_and_preserves_the_source(tmp_path):
    module, repo = _prepare_module()
    source, target, turbo = (tmp_path / name for name in ("source", "view", "turbo"))
    source.mkdir()
    native = turbo / "fsdp_turbo/models/kimi/kimi_k31"
    native.mkdir(parents=True)
    for name in (
        "configuration_kimi_k31.py",
        "modeling_kimi_linear.py",
        "modeling_kimi_k31.py",
        "moe.py",
        "kimi_k31_processor.py",
        "media_utils.py",
    ):
        (native / name).write_text("# native K3.1 source\n")
    config = {"model_type": "kimi_k31", "text_config": {"num_hidden_layers": 2}}
    (source / "config.json").write_text(json.dumps(config))
    (source / "model.safetensors").write_bytes(b"unchanged source weights")
    image_config = {
        "media_proc_cfg": {"patch_size": 14, "image_mean": [0.5, 0.5, 0.5]},
        "auto_map": {
            "AutoProcessor": "kimi_k3_processor.KimiK3Processor",
            "AutoImageProcessor": "kimi_k3_vision_processing.KimiK3VisionProcessor",
        },
        "image_processor_type": "KimiK3VisionProcessor",
    }
    (source / "preprocessor_config.json").write_text(json.dumps(image_config))
    (source / "kimi_k3_vision_processing.py").write_text('class KimiK3VisionProcessor:\n    model_type = "kimi_k3"\n')
    (source / "modeling_kimi_k3.py").write_text("# obsolete model implementation\n")
    source_config = (source / "config.json").read_bytes()
    module.prepare_view(source, target, turbo, repo)
    assert (source / "config.json").read_bytes() == source_config
    assert (target / "model.safetensors").is_symlink()
    assert (target / "model.safetensors").resolve() == source / "model.safetensors"
    view = json.loads((target / "config.json").read_text())
    assert view["auto_map"]["AutoConfig"] == "configuration_kimi_k31.KimiK31Config"
    assert (target / "modeling_kimi_k31_base.py").read_text() == "# native K3.1 source\n"
    processor = json.loads((target / "processor_config.json").read_text())
    assert processor["processor_class"] == "KimiK31Processor"
    image_view = json.loads((target / "preprocessor_config.json").read_text())
    assert image_view["media_proc_cfg"] == image_config["media_proc_cfg"]
    assert image_view["auto_map"]["AutoImageProcessor"] == "kimi_k31_vision_processing.KimiK31VisionProcessor"
    assert image_view["auto_map"]["AutoProcessor"] == "kimi_k31_processor.KimiK31Processor"
    assert image_view["image_processor_type"] == "KimiK31VisionProcessor"
    assert "class KimiK31VisionProcessor" in (target / "kimi_k31_vision_processing.py").read_text()
    assert not (target / "modeling_kimi_k3.py").exists()
    assert json.loads((source / "preprocessor_config.json").read_text()) == image_config
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        module.prepare_view(source, target, turbo, repo)
    with pytest.raises(ValueError, match="separate"):
        module.prepare_view(source, source / "nested", turbo, repo)


def test_model_view_rejects_unsupported_or_quantized_checkpoints(tmp_path):
    module, repo = _prepare_module()
    with pytest.raises(ValueError, match="native Kimi K3.1"):
        module.configure_model_view({"model_type": "other_model"})
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "kimi_k31", "quantization_config": {"bits": 4}}))
    with pytest.raises(ValueError, match="non-quantized"):
        module.prepare_view(source, tmp_path / "view", tmp_path / "turbo", repo)
    assert not (tmp_path / "view").exists()
