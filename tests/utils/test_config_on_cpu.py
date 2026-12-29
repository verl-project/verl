# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import unittest
from dataclasses import dataclass, field
from itertools import product

from omegaconf import OmegaConf
from omegaconf.errors import InterpolationKeyError

from verl.base_config import BaseConfig
from verl.utils import omega_conf_to_dataclass


@dataclass
class TestDataclass(BaseConfig):
    hidden_size: int = 0
    activation: str = "relu"


@dataclass
class TestTrainConfig(BaseConfig):
    batch_size: int = 0
    model: TestDataclass = field(default_factory=TestDataclass)
    override_config: dict = field(default_factory=dict)


@dataclass
class OptionalConfig:
    stages: list[str] | None = None
    optimizer: dict | None = None
    model: TestDataclass | None = None


_cfg_str = """train_config:
  _target_: tests.utils.test_config_on_cpu.TestTrainConfig
  batch_size: 32
  model:
    hidden_size: 768
    activation: relu
  override_config: {}"""


class TestConfigOnCPU(unittest.TestCase):
    """Test cases for configuration utilities on CPU.

    Test Plan:
    1. Test basic OmegaConf to dataclass conversion for simple nested structures
    2. Test nested OmegaConf to dataclass conversion for complex hierarchical configurations
    3. Verify all configuration values are correctly converted and accessible
    """

    def setUp(self):
        self.config = OmegaConf.create(_cfg_str)

    def test_omega_conf_to_dataclass(self):
        sub_cfg = self.config.train_config.model
        cfg = omega_conf_to_dataclass(sub_cfg, TestDataclass)
        self.assertEqual(cfg.hidden_size, 768)
        self.assertEqual(cfg.activation, "relu")
        assert isinstance(cfg, TestDataclass)

    def test_nested_omega_conf_to_dataclass(self):
        cfg = omega_conf_to_dataclass(self.config.train_config, TestTrainConfig)
        self.assertEqual(cfg.batch_size, 32)
        self.assertEqual(cfg.model.hidden_size, 768)
        self.assertEqual(cfg.model.activation, "relu")
        assert isinstance(cfg, TestTrainConfig)
        assert isinstance(cfg.model, TestDataclass)

    def test_subconfig_selects_from_root_without_resolving_input(self):
        self.config.defaults = {"activation": "gelu"}
        model = self.config.train_config.model
        model.activation = "${oc.select:defaults.activation,relu}"

        cfg = omega_conf_to_dataclass(model, TestDataclass)

        self.assertEqual(cfg.activation, "gelu")
        self.assertTrue(OmegaConf.is_interpolation(model, "activation"))

    def test_subconfig_resolves_parent_reference(self):
        model = self.config.train_config.model
        model.hidden_size = "${..batch_size}"

        cfg = omega_conf_to_dataclass(model, TestDataclass)

        self.assertEqual(cfg.hidden_size, 32)

    def test_subconfig_distinguishes_root_from_dataclass_defaults(self):
        marker = object()
        config = OmegaConf.create(
            {
                "batch_size": 64,
                "train_config": {
                    "model": {"hidden_size": "${batch_size}"},
                    "override_config": {"local_batch_size": "${..batch_size}", "marker": marker},
                },
            },
            flags={"allow_objects": True},
        )
        train = config.train_config
        before = OmegaConf.to_container(config, resolve=False)
        for root_struct, struct, root_readonly, readonly in product((None, True), repeat=4):
            with self.subTest(root_struct=root_struct, struct=struct, root_readonly=root_readonly, readonly=readonly):
                OmegaConf.set_struct(config, root_struct)
                OmegaConf.set_struct(train, struct)
                OmegaConf.set_readonly(config, root_readonly)
                OmegaConf.set_readonly(train, readonly)

                cfg = omega_conf_to_dataclass(train, TestTrainConfig)

                self.assertEqual(cfg.model.hidden_size, 64)
                self.assertEqual(cfg.override_config, {"local_batch_size": 0, "marker": marker})
                self.assertEqual(OmegaConf.to_container(config, resolve=False), before)

    def test_subconfig_resolves_optional_containers_during_merge(self):
        values = {"stages": ["actor"], "optimizer": {"lr": 1e-4}, "model": TestDataclass(hidden_size=512)}
        for name, value in values.items():
            for ref in ("${defaults.value}", "${..value}"):
                with self.subTest(field=name, ref=ref):
                    config = OmegaConf.create({"defaults": {"value": value, "child": {name: ref}}})
                    cfg = omega_conf_to_dataclass(config.defaults.child, OptionalConfig)
                    self.assertEqual(getattr(cfg, name), value)
                    self.assertTrue(OmegaConf.is_interpolation(config.defaults.child, name))

    def test_subconfig_selects_non_optional_dict_during_merge(self):
        self.config.defaults = {"ov": {"lr": 1e-4}}
        self.config.train_config.override_config = "${oc.select:defaults.ov,null}"

        cfg = omega_conf_to_dataclass(self.config.train_config, TestTrainConfig)

        self.assertEqual(cfg.override_config, {"lr": 1e-4})

    def test_subconfig_preserves_full_keys(self):
        paths = set()

        def stages(stage, *, _node_):
            paths.add(_node_._get_full_key(None))
            return [stage]

        OmegaConf.register_new_resolver("test_stages", stages)
        self.addCleanup(OmegaConf.clear_resolver, "test_stages")
        child = {"stages": "${test_stages:${...stage}}"}
        config = OmegaConf.create({"stage": "actor", "section": {"model": child}, "items": [{}, {}, child]})
        for node, path in ((config.section.model, "section.model"), (config["items"][2], "items[2]")):
            with self.subTest(resolver=path):
                paths.clear()
                cfg = omega_conf_to_dataclass(node, OptionalConfig)
                self.assertEqual(cfg.stages, ["actor"])
                self.assertEqual(paths, {f"{path}.stages"})
            with self.subTest(error=path):
                del node.stages
                node.hidden_size = "${missing}"
                with self.assertRaises(InterpolationKeyError) as error:
                    omega_conf_to_dataclass(node, TestDataclass)
                self.assertEqual(error.exception.full_key, f"{path}.hidden_size")


class TestPrintCfgCommand(unittest.TestCase):
    """Test suite for the print_cfg.py command-line tool."""

    def test_command_with_override(self):
        """Test that the command runs without error when overriding config values."""
        import subprocess

        # Run the command
        result = subprocess.run(
            ["python3", "scripts/print_cfg.py"],
            capture_output=True,
            text=True,
        )

        # Verify the command exited successfully
        self.assertEqual(result.returncode, 0, f"Command failed with stderr: {result.stderr}")

        # Verify the output contains expected config information
        self.assertIn("critic", result.stdout)
        self.assertIn("profiler", result.stdout)


if __name__ == "__main__":
    unittest.main()
