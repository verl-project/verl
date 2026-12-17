# Copyright 2026 Individual Contributor: Dawei Zhang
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

"""Keep Hugging Face hub kernels out of FSDP's CPU/meta initialization paths."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import transformers

from verl.utils.tensor import model as model_utils
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


def _make_engine(monkeypatch, model_type, hf_config=None):
    engine = object.__new__(FSDPEngine)
    engine.engine_config = SimpleNamespace(model_dtype="float32", forward_only=False)
    engine.model_config = SimpleNamespace(
        model_type=model_type,
        hf_config=hf_config if hf_config is not None else SimpleNamespace(tie_word_embeddings=False),
        local_path="unused-local-model",
        trust_remote_code=False,
        use_liger=False,
        fused_kernel_options=None,
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
    )
    engine.device_mesh = None
    engine.use_remove_padding = True
    engine.ulysses_sequence_parallel_size = 1
    monkeypatch.setattr(transformer_impl, "apply_monkey_patch", lambda **kwargs: None)
    monkeypatch.setattr(transformer_impl, "resolve_fused_kernel_backend", lambda backend: "triton")
    return engine


@pytest.mark.parametrize("version", ["4.51.0", "5.3.0", "5.18.0", "5.26.0"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("model_type", ["language_model", "value_model"])
def test_build_module_disables_hub_kernels_on_all_ranks(monkeypatch, version, rank, model_type):
    engine = _make_engine(monkeypatch, model_type)
    # A lazy module reload can give test collection a different module object.
    # Patch the reference the engine reads, regardless of import order.
    monkeypatch.setattr(transformer_impl.transformers, "__version__", version)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)

    loader = Mock(side_effect=lambda **kwargs: torch.nn.Linear(4, 4))
    monkeypatch.setattr(
        model_utils, "get_hf_auto_model_class", lambda **kwargs: SimpleNamespace(from_pretrained=loader)
    )
    monkeypatch.setattr(transformers.AutoModelForTokenClassification, "from_pretrained", loader)

    module = engine._build_module()

    loader.assert_called_once()
    kwargs = loader.call_args.kwargs
    assert kwargs["config"] is engine.model_config.hf_config
    assert kwargs["pretrained_model_name_or_path"] == engine.model_config.local_path
    assert kwargs["torch_dtype"] == torch.float32
    if version.startswith("5."):
        assert kwargs["use_kernels"] is False
    else:
        assert "use_kernels" not in kwargs
    assert module.weight.device.type == ("cpu" if rank == 0 else "meta")


@pytest.mark.parametrize("is_vlm", [False, True])
@pytest.mark.parametrize("loading_kwargs", [{}, {"use_kernels": False}])
def test_valuehead_fallback_forwards_loading_kwargs(monkeypatch, is_vlm, loading_kwargs):
    config = SimpleNamespace()
    base_model = torch.nn.Linear(4, 4)
    base_model.config = config
    wrapped_model = SimpleNamespace(pretrained_model=base_model)
    token_loader = Mock(side_effect=ValueError("No token-classification mapping"))
    base_loader = Mock(return_value=base_model)
    wrapper_loader = Mock(return_value=wrapped_model)
    monkeypatch.setattr(transformers.AutoModelForTokenClassification, "from_pretrained", token_loader)
    monkeypatch.setattr(model_utils, "is_trl_available", lambda: True)
    monkeypatch.setattr(model_utils, "patch_valuehead_model", Mock())
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText, "_model_mapping", {type(config): object} if is_vlm else {}
    )
    auto_class = transformers.AutoModelForImageTextToText if is_vlm else transformers.AutoModelForCausalLM
    monkeypatch.setattr(auto_class, "from_pretrained", base_loader)

    # Avoid a dependency on either the legacy or experimental TRL package layout.
    trl = ModuleType("trl")
    trl.experimental = ModuleType("trl.experimental")
    trl.experimental.ppo = ModuleType("trl.experimental.ppo")
    trl.experimental.ppo.AutoModelForCausalLMWithValueHead = SimpleNamespace(from_pretrained=wrapper_loader)
    monkeypatch.setitem(sys.modules, "trl", trl)
    monkeypatch.setitem(sys.modules, "trl.experimental", trl.experimental)
    monkeypatch.setitem(sys.modules, "trl.experimental.ppo", trl.experimental.ppo)

    result = model_utils.load_valuehead_model("local-model", torch.float32, config, False, **loading_kwargs)

    assert result is wrapped_model
    for loader in (token_loader, base_loader):
        loader.assert_called_once()
        if loading_kwargs:
            assert loader.call_args.kwargs["use_kernels"] is False
        else:
            assert "use_kernels" not in loader.call_args.kwargs
    # TRL wraps the already loaded module; loading kwargs belong to the base loader.
    wrapper_loader.assert_called_once_with(base_model)


def test_build_module_loads_local_checkpoint_on_meta_without_kernelizing(monkeypatch, tmp_path):
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("This integration test exercises the Transformers 5 hub-kernel loading API")

    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    transformers.LlamaForCausalLM(config).save_pretrained(tmp_path)
    engine = _make_engine(monkeypatch, "language_model", config)
    engine.model_config.local_path = str(tmp_path)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(model_utils, "get_hf_auto_model_class", lambda **kwargs: transformers.AutoModelForCausalLM)

    kernel_settings = []

    def set_use_kernels(model, enabled, *args, **kwargs):
        kernel_settings.append(enabled)
        if enabled:
            raise ValueError("Unsupported device type 'meta'")

    monkeypatch.setattr(transformers.PreTrainedModel, "set_use_kernels", set_use_kernels)
    module = engine._build_module()

    assert kernel_settings == [False]
    assert all(parameter.is_meta for parameter in module.parameters())
