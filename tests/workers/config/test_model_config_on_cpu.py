# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright Amazon.com and/or its affiliates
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
import json
import os
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from verl.workers.config import model as model_config
from verl.workers.config.model import HFModelConfig


class TestHFModelConfigCPU:
    model_path = os.path.expanduser("~/models/Qwen/Qwen2.5-0.5B")  # Just a path string, not loaded

    def test_target_modules_accepts_list_via_omegaconf(self):
        """
        Test that target_modules field accepts both string and list values
        when merging OmegaConf configs (simulates CLI override behavior).

        The purpose is to ensure we can pass
        actor_rollout_ref.model.target_modules='["k_proj","o_proj","down_proj","q_proj"]'
        """

        # Create structured config from the dataclass defaults
        # This is what omega_conf_to_dataclass does internally
        cfg_from_dataclass = OmegaConf.structured(HFModelConfig)

        # Simulate CLI override with target_modules as a list
        cli_config = OmegaConf.create(
            {
                "path": self.model_path,
                "target_modules": ["k_proj", "o_proj", "q_proj", "v_proj"],
            }
        )

        # This merge should NOT raise ValidationError
        # Before the fix (target_modules: str), this would fail with:
        # "Cannot convert 'ListConfig' to string"
        merged = OmegaConf.merge(cfg_from_dataclass, cli_config)

        # Verify the list was merged correctly
        assert list(merged.target_modules) == ["k_proj", "o_proj", "q_proj", "v_proj"]

    def test_target_modules_accepts_none_via_omegaconf(self):
        """Test that target_modules still accepts None values."""

        cfg_from_dataclass = OmegaConf.structured(HFModelConfig)

        cli_config = OmegaConf.create(
            {
                "path": self.model_path,
                "target_modules": None,
            }
        )

        merged = OmegaConf.merge(cfg_from_dataclass, cli_config)
        assert merged.target_modules is None

    def test_target_modules_accepts_string_via_omegaconf(self):
        """Test that target_modules still accepts string values."""

        cfg_from_dataclass = OmegaConf.structured(HFModelConfig)

        cli_config = OmegaConf.create(
            {
                "path": self.model_path,
                "target_modules": "all-linear",
            }
        )

        merged = OmegaConf.merge(cfg_from_dataclass, cli_config)
        assert merged.target_modules == "all-linear"

    def test_target_modules_raises_on_invalid_type(self):
        """Test that __post_init__ raises TypeError for invalid target_modules types."""
        base_config = OmegaConf.structured(HFModelConfig)
        invalid_cli_config = OmegaConf.create(
            {
                "path": self.model_path,
                "target_modules": [1, 2, 3],  # list of ints instead of strings
            }
        )
        merged_config = OmegaConf.merge(base_config, invalid_cli_config)
        with pytest.raises(TypeError):
            OmegaConf.to_object(merged_config)


@pytest.mark.parametrize(
    ("vendor_name", "device_name", "expected_backend"),
    [
        ("nvidia", "NVIDIA H100", "tilelang"),
        ("huawei", "Ascend910B2C", "triton"),
        ("huawei", "Ascend910_95", "tilelang"),
        ("huawei", "Ascend950PR", "tilelang"),
        ("amd", "AMD Instinct MI300X", "triton"),
        ("intel", "Intel XPU", "triton"),
    ],
)
def test_auto_fused_kernel_backend(monkeypatch, vendor_name: str, device_name: str, expected_backend: str):
    platform = SimpleNamespace(
        vendor_name=vendor_name,
        is_available=lambda: True,
        device_module=SimpleNamespace(get_device_name=lambda: device_name),
    )
    monkeypatch.setattr(model_config, "get_platform", lambda: platform)
    monkeypatch.setattr(model_config, "_is_tilelang_available", lambda _vendor: True)

    assert model_config._resolve_fused_kernel_backend("auto") == expected_backend


@pytest.mark.parametrize(
    ("vendor_name", "device_name"),
    [
        ("nvidia", "NVIDIA H100"),
        ("huawei", "Ascend910_95"),
        ("huawei", "Ascend950PR"),
    ],
)
def test_auto_fused_kernel_backend_falls_back_when_tilelang_unavailable(
    monkeypatch, vendor_name: str, device_name: str
):
    platform = SimpleNamespace(
        vendor_name=vendor_name,
        is_available=lambda: True,
        device_module=SimpleNamespace(get_device_name=lambda: device_name),
    )
    monkeypatch.setattr(model_config, "get_platform", lambda: platform)
    monkeypatch.setattr(model_config, "_is_tilelang_available", lambda _vendor: False)

    assert model_config._resolve_fused_kernel_backend("auto") == "triton"


def test_auto_fused_kernel_backend_defers_on_cpu_only_ray_actor(monkeypatch):
    def fail_device_name():
        raise AssertionError("CPU-only Ray actor must not query accelerator device name")

    cpu_actor_platform = SimpleNamespace(
        vendor_name="huawei",
        is_available=lambda: False,
        device_module=SimpleNamespace(get_device_name=fail_device_name),
    )
    monkeypatch.setattr(model_config, "get_platform", lambda: cpu_actor_platform)

    # Simulate HFModelConfig.__post_init__ inside TaskRunnerV1 (0 visible accelerators):
    deferred = model_config.resolve_fused_kernel_backend("auto", defer_if_unavailable=True)
    assert deferred == "auto"
    assert model_config.resolve_fused_kernel_backend("auto", defer_if_unavailable=False) == "triton"

    # Simulate deserialized config reaching an Ascend 950 / NVIDIA worker with visible accelerator:
    worker_platform = SimpleNamespace(
        vendor_name="huawei",
        is_available=lambda: True,
        device_module=SimpleNamespace(get_device_name=lambda: "Ascend910_95"),
    )
    monkeypatch.setattr(model_config, "get_platform", lambda: worker_platform)
    monkeypatch.setattr(model_config, "_is_tilelang_available", lambda _vendor: True)

    assert model_config.resolve_fused_kernel_backend(deferred) == "tilelang"


def test_auto_fused_kernel_backend_falls_back_when_npu_name_is_unavailable(monkeypatch):
    def get_device_name():
        raise RuntimeError("NPU is not visible")

    platform = SimpleNamespace(
        vendor_name="huawei",
        is_available=lambda: True,
        device_module=SimpleNamespace(get_device_name=get_device_name),
    )
    monkeypatch.setattr(model_config, "get_platform", lambda: platform)
    monkeypatch.setattr(model_config, "_is_tilelang_available", lambda _vendor: True)

    assert model_config._resolve_fused_kernel_backend("auto") == "triton"


def test_explicit_fused_kernel_backend_does_not_detect_platform(monkeypatch):
    def fail_if_called():
        raise AssertionError("explicit backends must not trigger platform detection")

    monkeypatch.setattr(model_config, "get_platform", fail_if_called)

    assert model_config._resolve_fused_kernel_backend("liger") == "liger"


def _unknown_model_type_dir(tmp_path):
    config = {"model_type": "verl_test_unknown_moe", "architectures": ["UnknownForCausalLM"]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "generation_config.json").write_text("{}")
    return str(tmp_path)


def test_unknown_model_type_falls_back_to_vllm_config_loader(monkeypatch, tmp_path):
    """A model type Transformers does not register is loaded through vLLM's config loader."""
    import sys
    import types

    from transformers import PretrainedConfig

    calls = []

    def get_config(path, trust_remote_code=False, **kwargs):
        calls.append(path)
        return PretrainedConfig(architectures=["UnknownForCausalLM"])

    vllm_config_mod = types.ModuleType("vllm.transformers_utils.config")
    vllm_config_mod.get_config = get_config
    for name in ("vllm", "vllm.transformers_utils"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils.config", vllm_config_mod)

    path = _unknown_model_type_dir(tmp_path)
    config = HFModelConfig(path=path, load_tokenizer=False)

    assert calls == [path]
    assert config.architectures == ["UnknownForCausalLM"]


def test_unknown_model_type_without_vllm_raises_transformers_error(monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(sys.modules, "vllm.transformers_utils.config", None)

    with pytest.raises(ValueError, match="verl_test_unknown_moe"):
        HFModelConfig(path=_unknown_model_type_dir(tmp_path), load_tokenizer=False)
