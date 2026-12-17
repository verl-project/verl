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

from __future__ import annotations

from pathlib import Path
import re
import shlex
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.config import HFModelConfig
from verl.workers.engine.fsdp.models.monkey_patch import supports_packed_cu_seqlens
from verl.workers.engine.fsdp.models.step5 import Step5HFModelConfig


def test_step5_registers_before_each_hf_load(monkeypatch):
    calls = []
    step5 = ModuleType("fsdp_turbo.models.step.step5")
    step5.Step5VLConfig = object()
    step5.Step5Processor = object()
    step5.register_step5 = lambda: calls.append("register")

    def register_processor(config, processor, *, exist_ok):
        assert (config, processor, exist_ok) == (step5.Step5VLConfig, step5.Step5Processor, True)
        calls.append("processor")

    def fake_post_init(self):
        self.hf_config = SimpleNamespace(
            auto_map={"AutoModelForCausalLM": "modeling_step5.Step5ForConditionalGeneration"},
            text_config=SimpleNamespace(validate_training_kernels=lambda: calls.append("validate_kernels")),
        )
        calls.append("load")

    monkeypatch.setattr("transformers.AutoProcessor.register", register_processor)
    monkeypatch.setitem(sys.modules, step5.__name__, step5)
    monkeypatch.setattr(HFModelConfig, "__post_init__", fake_post_init)
    config = OmegaConf.create({"_target_": "verl.workers.engine.fsdp.models.step5.Step5HFModelConfig", "path": "model"})

    for _ in range(2):
        cfg_obj = omega_conf_to_dataclass(config)
        assert type(cfg_obj) is Step5HFModelConfig
        assert cfg_obj.hf_config.prepare_for_fsdp is True
        assert cfg_obj.hf_config.defer_weight_loading is True
        assert not hasattr(cfg_obj.hf_config, "auto_map")
    assert calls == ["register", "processor", "load", "validate_kernels"] * 2


def test_step5_rejects_fused_kernels_and_liger(monkeypatch):
    step5 = ModuleType("fsdp_turbo.models.step.step5")
    step5.Step5VLConfig = object()
    step5.Step5Processor = object()
    step5.register_step5 = lambda: None
    monkeypatch.setattr("transformers.AutoProcessor.register", lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, step5.__name__, step5)
    monkeypatch.setattr(HFModelConfig, "__post_init__", lambda self: setattr(self, "hf_config", SimpleNamespace()))

    with pytest.raises(ValueError, match="standard logits forward"):
        Step5HFModelConfig(path="model", use_fused_kernels=True)
    with pytest.raises(ValueError, match="standard logits forward"):
        Step5HFModelConfig(path="model", use_liger=True)


def test_step5_config_loads_image_processor_and_turbo_model(tmp_path):
    pytest.importorskip("fsdp_turbo", exc_type=ModuleNotFoundError)
    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from fsdp_turbo.models.step.step5 import Step5Config, Step5Processor, Step5VisionConfig, Step5VLConfig
    from fsdp_turbo.models.utils import get_model_by_name

    markers = ["<im_patch>", "<im_start>", "<im_end>", "<patch_start>", "<patch_end>", "<patch_newline>"]
    vocab = {token: index for index, token in enumerate(["<unk>", "image", *markers])}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.add_special_tokens(markers)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<unk>")
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    tokenizer.save_pretrained(tmp_path)
    vl_cfg = Step5VLConfig(
        architectures=["Step5ForConditionalGeneration"],
        text_config=Step5Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_nextn_predict_layers=0,
            num_attention_heads=2,
            num_attention_groups=2,
            head_dim=8,
            moe_layer_list=[1],
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=16,
            share_expert_dim=16,
            sparse_config=None,
        ),
        vision_config=Step5VisionConfig(image_size=28, patch_size=14, width=16, layers=1, heads=2),
        image_token_id=vocab["<im_patch>"],
        image_token_len=3,
        patch_token_len=2,
        freeze_vision_encoder=True,
        freeze_vision_projector=True,
    )
    vl_cfg.save_pretrained(tmp_path)

    config = OmegaConf.create(
        {"_target_": "verl.workers.engine.fsdp.models.step5.Step5HFModelConfig", "path": str(tmp_path)}
    )
    model_cfg = omega_conf_to_dataclass(config)
    assert isinstance(model_cfg.processor, Step5Processor)
    assert model_cfg.hf_config.prepare_for_fsdp is True
    text = model_cfg.processor.apply_chat_template([{"role": "user", "content": "<im_patch>image"}], tokenize=False)
    inputs = model_cfg.processor(text=text, images=Image.new("RGB", (28, 28)), return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 3, 28, 28)
    prompt_ids = model_cfg.processor.prepare_rollout_prompt_ids(inputs.input_ids[0].tolist())
    assert prompt_ids == [vocab["<im_patch>"], vocab["image"]]

    # Verify standard FSDPTurbo get_model_by_name("step5") + supports_packed_cu_seqlens + meta init
    turbo_cls = get_model_by_name("step5")
    assert turbo_cls is not None
    from accelerate import init_empty_weights

    with init_empty_weights():
        meta_model = turbo_cls.from_pretrained(str(tmp_path), config=model_cfg.hf_config, torch_dtype=torch.bfloat16)
    assert supports_packed_cu_seqlens(meta_model) is True
    assert hasattr(meta_model.model.layers[1].moe, "experts")
    assert meta_model.model.norm.weight.dtype == torch.float32
    assert meta_model.lm_head.weight.dtype == torch.bfloat16
    assert not any(p.requires_grad for p in meta_model.vision_model.parameters())
    assert not any(p.requires_grad for p in meta_model.vit_large_projector.parameters())


def test_launch_script_composes_cleanly_with_hydra():
    script = Path(__file__).resolve().parents[3] / "examples/ascend_extras/grpo_trainer/run_step5_fsdp_turbo.sh"
    text = script.read_text(encoding="utf-8")

    # Join line continuations inside FSDP_APPLY_MODULES from the actual script so we test the real string!
    joined_text = text.replace("'\\\n'", "")
    apply_match = re.search(r"^FSDP_APPLY_MODULES='([^']+)'", joined_text, re.M)
    assert apply_match, "FSDP_APPLY_MODULES definition not found in launch script"
    real_apply_modules = apply_match.group(1)

    vars_map = {
        "PROJECT_NAME": "GRPO-Step5",
        "EXPERIMENT_NAME": "GRPO-Step5-FSDPTurbo",
        "MODEL_PATH": "/tmp/step5-ckpt",
        "MODEL_NAME": "step5",
        "TRAIN_FILE": "/tmp/train.parquet",
        "TEST_FILE": "/tmp/val.parquet",
        "NNODES": "1",
        "NDEVICES_PER_NODE": "8",
        "GEN_TP": "4",
        "FSDP_SIZE": "8",
        "EP_SIZE": "8",
        "EP_DISPATCHER": "custom_deepep_forward",
        "USE_DEEPEP_LAYOUT": "True",
        "ENABLE_R3": "true",
        "MOE_NUM_EXPERTS": "16",
        "USE_SWAP_ADAMW": "true",
        "USE_SWAP_PIN_MEMORY": "False",
        "USE_REMOVE_PADDING": "true",
        "max_prompt_length": "1024",
        "max_response_length": "2048",
        "max_model_len": "3072",
        "ACTOR_TURBO": "actor_rollout_ref.actor.fsdp_config.turbo_config",
        "FSDP_APPLY_MODULES": real_apply_modules,
        "HOOK_MODULES": "['model.layers.{*}']",
        "EXPERT_APPLY_MODULES": "['model.layers.{*}.moe.experts']",
        "ROUTER_REPLAY_MODULES": "['model.layers.{*}.moe']",
        "RECOMPUTE_PLAN": "['model.layers.{*}','vision_model.transformer.resblocks.{*}']",
        "ROUTER_REPLAY_MODE": "R3",
    }
    overrides = []
    for block in ("DATA", "MODEL", "ACTOR", "ROLLOUT", "TRAINER"):
        m = re.search(rf"^{block}=\(\n(.*?)^\)", joined_text, re.M | re.S)
        assert m, f"{block} block not found"
        for line in m.group(1).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for k, v in vars_map.items():
                line = line.replace(f"${{{k}}}", v)
            overrides.extend(shlex.split(line))

    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=overrides)
    assert cfg.actor_rollout_ref.rollout.name == "vllm"
    assert cfg.actor_rollout_ref.actor.fsdp_config.router_replay.mode == "R3"
    turbo_dict = OmegaConf.to_container(cfg.actor_rollout_ref.actor.fsdp_config.turbo_config, resolve=True)
    fsdp_plan_dict = turbo_dict["distributed"]["fsdp_plan"]
    assert fsdp_plan_dict["apply_modules"]["model.layers.{*}"] == {
        "output_dtype": None,
        "cast_forward_inputs": False,
    }
    assert fsdp_plan_dict["apply_modules"]["model.norm"]["param_dtype"] == "fp32"

    try:
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass
    except ModuleNotFoundError:
        return
    parsed_turbo = _dict_to_dataclass(FSDPTurboConfig, turbo_dict)
    assert parsed_turbo.distributed.ep_plan.use_swiglu is False
    assert parsed_turbo.distributed.ep_plan.dispatcher == "custom_deepep_forward"


def test_fsdp_turbo_engine_delegates_sharded_load_and_iter_hf_weights(monkeypatch):
    from verl.workers.engine.fsdp import fsdp_turbo_impl

    calls = []

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.empty(2, 2, device="meta"))

        def load_sharded_hf_weights(self, local_path, *, device, cpu_offload):
            calls.append(("load", local_path, device, cpu_offload))

        def iter_hf_weights(self, *, device):
            calls.append(("iter", device))
            yield ("w", torch.zeros(2, 2, dtype=torch.bfloat16))

    class DummyTurbo:
        def __init__(self, cfg, model):
            calls.append(("turbo_init",))
            self.model = model

    fake_mod = ModuleType("fsdp_turbo.fsdp_turbo")
    fake_mod.FSDPTurbo = DummyTurbo
    monkeypatch.setitem(sys.modules, "fsdp_turbo.fsdp_turbo", fake_mod)
    monkeypatch.setattr(fsdp_turbo_impl, "get_device_id", lambda: "npu:0")
    monkeypatch.setattr(fsdp_turbo_impl, "supports_packed_cu_seqlens", lambda m: True)

    def _forbidden_full_load(*args, **kwargs):
        raise AssertionError("fsdp2_load_full_state_dict must not be called when defer_weight_loading=True")

    monkeypatch.setattr(fsdp_turbo_impl, "fsdp2_load_full_state_dict", _forbidden_full_load)

    engine = fsdp_turbo_impl.FSDPTurboEngineWithLMHead.__new__(fsdp_turbo_impl.FSDPTurboEngineWithLMHead)
    engine.model_config = SimpleNamespace(
        local_path="/tmp/fake-step5",
        hf_config=SimpleNamespace(defer_weight_loading=True),
    )
    engine.engine_config = SimpleNamespace(offload_policy=False, forward_only=False)
    engine.fsdp_turbo_config = SimpleNamespace(distributed=SimpleNamespace(fsdp_plan=SimpleNamespace(cpu_offload=False)))
    engine._is_offload_param = True
    engine._is_offload_optimizer = False

    dummy = DummyModel()
    built = engine._build_fsdp_module(dummy)
    assert built is dummy
    engine.module = built
    weights_iter, peft_cfg = engine._get_per_tensor_param()
    assert peft_cfg is None
    exported = list(weights_iter)
    assert len(exported) == 1 and exported[0][0] == "w"
    assert calls == [
        ("turbo_init",),
        ("load", "/tmp/fake-step5", "npu:0", True),
        ("iter", "npu:0"),
    ]
