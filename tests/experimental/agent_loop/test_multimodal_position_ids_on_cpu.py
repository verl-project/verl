# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

import torch

from verl.experimental.agent_loop.agent_loop import AgentLoopWorker


def test_compute_position_ids_accepts_processor_rope_kwargs_hook():
    class Processor:
        def get_rope_index_kwargs(self, multi_modal_inputs):
            return {"audio_seqlens": multi_modal_inputs["feature_attention_mask"].sum(-1)}

        def get_rope_index(
            self,
            *,
            input_ids,
            attention_mask,
            image_grid_thw,
            video_grid_thw,
            audio_seqlens,
        ):
            del attention_mask, image_grid_thw, video_grid_thw
            torch.testing.assert_close(audio_seqlens, torch.tensor([2]))
            return torch.zeros((3, 1, input_ids.shape[-1]), dtype=torch.long), None

    worker = type("Worker", (), {"processor": Processor()})()
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    multi_modal_inputs = {"feature_attention_mask": torch.tensor([[1, 1, 0]], dtype=torch.long)}

    position_ids = AgentLoopWorker._compute_position_ids(
        worker,
        input_ids,
        attention_mask,
        multi_modal_inputs,
    )

    assert position_ids.shape == (1, 4, 3)
    torch.testing.assert_close(position_ids[:, 0], torch.tensor([[0, 1, 2]]))


def test_compute_position_ids_synthesizes_required_mm_token_type_ids_when_absent():
    captured = {}

    class StrictRopeProcessor:
        image_token_id = 10
        video_token_id = 11

        def get_rope_index(
            self,
            input_ids,
            mm_token_type_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=None,
        ):
            del image_grid_thw, video_grid_thw, attention_mask
            captured["mm_token_type_ids"] = mm_token_type_ids.clone()
            seq_len = input_ids.shape[-1]
            pos = torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len)
            return pos, None

    worker = type("Worker", (), {"processor": StrictRopeProcessor()})()

    # 1. Pure text trajectory where multi_modal_inputs is empty ({})
    text_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    text_mask = torch.ones_like(text_ids)
    pos_text = AgentLoopWorker._compute_position_ids(worker, text_ids, text_mask, {})
    assert pos_text.shape == (1, 4, 4)
    torch.testing.assert_close(captured["mm_token_type_ids"], torch.zeros_like(text_ids))

    # 2. Mixed vision tokens when processor did not populate "mm_token_type_ids" in multi_modal_inputs
    mm_ids = torch.tensor([[1, 10, 10, 11, 2]], dtype=torch.long)
    mm_mask = torch.ones_like(mm_ids)
    pos_mm = AgentLoopWorker._compute_position_ids(worker, mm_ids, mm_mask, {})
    assert pos_mm.shape == (1, 4, 5)
    torch.testing.assert_close(captured["mm_token_type_ids"], torch.tensor([[0, 1, 1, 2, 0]], dtype=torch.long))


def test_hf_processor_resolves_dynamic_module_rope_class_from_auto_map(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from transformers import PretrainedConfig, PreTrainedModel

    from verl.utils.tokenizer import tokenizer as tok_mod

    class CustomRemoteConfig(PretrainedConfig):
        model_type = "custom_remote_mrope_vlm_test"

    class CustomRemoteModel(PreTrainedModel):
        config_class = CustomRemoteConfig

        def get_rope_index(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, **kwargs):
            del image_grid_thw, video_grid_thw, kwargs
            assert self.config.model_type == "custom_remote_mrope_vlm_test"
            assert mm_token_type_ids.shape == input_ids.shape
            seq_len = input_ids.shape[-1]
            return torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len), None

    class CustomRemoteForConditionalGeneration(PreTrainedModel):
        config_class = CustomRemoteConfig

        def get_rope_index(self, *args, **kwargs):
            return self.model.get_rope_index(*args, **kwargs)

    class CustomRemoteProcessor:
        image_token = "<|image_pad|>"
        image_token_id = 10
        video_token = "<|video_pad|>"
        video_token_id = 11

        def __init__(self):
            self.image_processor = type("Qwen2VLImageProcessorFast", (), {})()
            self.tokenizer = SimpleNamespace(
                encode=lambda s, add_special_tokens=False: [10] if s == "<|image_pad|>" else [11]
            )

    cfg = CustomRemoteConfig()
    cfg.auto_map = {"AutoModelForCausalLM": "modeling_custom_remote.CustomRemoteForConditionalGeneration"}

    fake_mod_name = "transformers_modules.custom_remote_mrope_vlm_test.modeling_custom_remote"
    fake_mod = SimpleNamespace(
        CustomRemoteModel=CustomRemoteModel,
        CustomRemoteForConditionalGeneration=CustomRemoteForConditionalGeneration,
    )
    CustomRemoteModel.__module__ = fake_mod_name
    CustomRemoteForConditionalGeneration.__module__ = fake_mod_name
    monkeypatch.setitem(__import__("sys").modules, fake_mod_name, fake_mod)

    import transformers
    import transformers.dynamic_module_utils as dmu

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: CustomRemoteProcessor())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: cfg)
    monkeypatch.setattr(
        dmu,
        "get_class_from_dynamic_module",
        lambda class_ref, *a, **kw: getattr(fake_mod, class_ref.split(".")[-1]),
    )

    proc = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc is not None
    assert hasattr(proc, "get_rope_index")
    assert tok_mod.uses_vision_token_expansion(proc) is True

    worker = type("Worker", (), {"processor": proc})()
    ids = torch.tensor([[1, 10, 2]], dtype=torch.long)
    pos = AgentLoopWorker._compute_position_ids(worker, ids, torch.ones_like(ids), {})
    assert pos.shape == (1, 4, 3)


def test_hf_processor_resolves_cross_submodule_owner_over_imported_model(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import transformers
    import transformers.dynamic_module_utils as dmu
    from transformers import PretrainedConfig, PreTrainedModel

    from verl.utils.tokenizer import tokenizer as tok_mod

    class SubmodConfig(PretrainedConfig):
        model_type = "custom_cross_submod_vlm_test"

    class UnrelatedImportedModel(PreTrainedModel):
        config_class = PretrainedConfig

        def get_rope_index(self, *args, **kwargs):
            raise AssertionError("Should never bind unrelated imported model get_rope_index")

    class CrossSubmoduleBackbone(PreTrainedModel):
        config_class = SubmodConfig

        def get_rope_index(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, **kwargs):
            del mm_token_type_ids, image_grid_thw, video_grid_thw, kwargs
            seq_len = input_ids.shape[-1]
            return (torch.arange(seq_len, dtype=torch.long) + 100).view(1, 1, seq_len).expand(3, 1, seq_len), None

    class WrapperForConditionalGeneration(PreTrainedModel):
        config_class = SubmodConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = CrossSubmoduleBackbone(config)

        def get_rope_index(self, *args, **kwargs):
            return self.model.get_rope_index(*args, **kwargs)

    class CustomProc:
        image_token_id = 10
        video_token_id = 11

        def __init__(self):
            self.image_processor = type("Qwen2VLImageProcessorFast", (), {})()

    backbone_mod_name = "transformers_modules.custom_cross_submod_vlm_test.backbone"
    wrapper_mod_name = "transformers_modules.custom_cross_submod_vlm_test.modeling_wrapper"
    UnrelatedImportedModel.__module__ = "transformers.models.fake_other.modeling_fake"
    CrossSubmoduleBackbone.__module__ = backbone_mod_name
    WrapperForConditionalGeneration.__module__ = wrapper_mod_name

    # Put UnrelatedImportedModel first in module namespace to ensure declaration/import order cannot hijack binding.
    wrapper_mod = SimpleNamespace(
        UnrelatedImportedModel=UnrelatedImportedModel,
        CrossSubmoduleBackbone=CrossSubmoduleBackbone,
        WrapperForConditionalGeneration=WrapperForConditionalGeneration,
    )
    monkeypatch.setitem(
        __import__("sys").modules, backbone_mod_name, SimpleNamespace(CrossSubmoduleBackbone=CrossSubmoduleBackbone)
    )
    monkeypatch.setitem(__import__("sys").modules, wrapper_mod_name, wrapper_mod)

    cfg = SubmodConfig()
    cfg.auto_map = {"AutoModelForImageTextToText": "modeling_wrapper.WrapperForConditionalGeneration"}
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: CustomProc())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: cfg)
    monkeypatch.setattr(
        dmu,
        "get_class_from_dynamic_module",
        lambda class_ref, *a, **kw: getattr(wrapper_mod, class_ref.split(".")[-1]),
    )

    proc = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc is not None
    vis_pos, _ = proc.get_rope_index(torch.tensor([[1, 2]]), torch.zeros((1, 2), dtype=torch.long))
    torch.testing.assert_close(vis_pos[:, 0], torch.tensor([[100, 101], [100, 101], [100, 101]]))


def test_hf_processor_rejects_unresolvable_delegator_and_preserves_named_processors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest
    import transformers
    import transformers.dynamic_module_utils as dmu
    from transformers import PretrainedConfig, PreTrainedModel

    from verl.utils.tokenizer import tokenizer as tok_mod

    class OrphanConfig(PretrainedConfig):
        model_type = "custom_orphan_delegator_vlm_test"

    class OrphanDelegator(PreTrainedModel):
        config_class = OrphanConfig

        def get_rope_index(self, *args, **kwargs):
            return self.model.get_rope_index(*args, **kwargs)

    class CustomVisionProc:
        def __init__(self):
            self.image_processor = type("Qwen2VLImageProcessorFast", (), {})()

    orphan_mod_name = "transformers_modules.custom_orphan_delegator_vlm_test.modeling_orphan"
    OrphanDelegator.__module__ = orphan_mod_name
    orphan_mod = SimpleNamespace(OrphanDelegator=OrphanDelegator)
    monkeypatch.setitem(__import__("sys").modules, orphan_mod_name, orphan_mod)

    cfg = OrphanConfig()
    cfg.auto_map = {"AutoModelForCausalLM": "modeling_orphan.OrphanDelegator"}

    # 1. Custom vision-expanding processor must NOT receive a broken wrapper delegating to self.model.
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: CustomVisionProc())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: cfg)
    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, **kw: OrphanDelegator)
    with pytest.warns(UserWarning, match="Unable to unwrap delegating get_rope_index owner"):
        assert tok_mod.hf_processor(str(tmp_path), trust_remote_code=True) is None

    # 2. Named built-in processor must NOT be discarded if dynamic probe fails.
    Gemma4Processor = type(
        "Gemma4Processor", (), {"validate_inputs": lambda self, *a, **kw: (_ for _ in ()).throw(RuntimeError("strict"))}
    )
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: Gemma4Processor())
    monkeypatch.setattr(
        dmu,
        "get_class_from_dynamic_module",
        lambda *a, **kw: (_ for _ in ()).throw(ImportError("missing optional kernel during CPU merger")),
    )
    preserved = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert preserved is not None
    assert preserved.validate_inputs() is None
