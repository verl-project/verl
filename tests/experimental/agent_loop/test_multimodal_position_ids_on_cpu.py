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

    # 2. Named built-in processor must preserve its built-in handling and never probe broken dynamic auto_map.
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


def test_hf_processor_handles_dynamic_1d_vision_expansion_and_init_subclass_priority(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest
    import transformers
    import transformers.dynamic_module_utils as dmu
    from transformers import PretrainedConfig, PreTrainedModel

    from verl.utils.tokenizer import tokenizer as tok_mod

    class Custom1DConfig(PretrainedConfig):
        model_type = "custom_1d_vision_expand_vlm_test"

    class Custom1DModel(PreTrainedModel):
        config_class = Custom1DConfig

    class CustomVisionExpandingProc:
        def __init__(self):
            self.image_processor = type("Qwen2VLImageProcessorFast", (), {})()

    mod_1d_name = "transformers_modules.custom_1d_vision_expand_vlm_test.modeling_1d"
    Custom1DModel.__module__ = mod_1d_name
    monkeypatch.setitem(__import__("sys").modules, mod_1d_name, SimpleNamespace(Custom1DModel=Custom1DModel))

    cfg_1d = Custom1DConfig()
    cfg_1d.auto_map = {"AutoModelForImageTextToText": "modeling_1d.Custom1DModel"}
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: CustomVisionExpandingProc())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: cfg_1d)
    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, **kw: Custom1DModel)

    # 1. Dynamic 1D-RoPE VLM with Qwen2VLImageProcessor* must keep its processor without indexing CONFIG_MAPPING.
    proc_1d = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc_1d is not None
    assert tok_mod.uses_vision_token_expansion(proc_1d) is True
    assert not hasattr(proc_1d, "get_rope_index")

    # 2. Assigned subclass in __init__ must take precedence over base-class annotation, and super() overrides
    #    that cannot execute against a processor receiver must be rejected if not pure passthrough.
    class SubBackboneConfig(PretrainedConfig):
        model_type = "custom_annotated_subbackbone_test"

    class BaseBackbone(PreTrainedModel):
        config_class = SubBackboneConfig

        def get_rope_index(self, input_ids, **kwargs):
            del kwargs
            seq_len = input_ids.shape[-1]
            return torch.zeros((3, 1, seq_len), dtype=torch.long), None

    class ConcreteSubBackbone(BaseBackbone):
        def get_rope_index(self, input_ids, **kwargs):
            del kwargs
            seq_len = input_ids.shape[-1]
            return (torch.arange(seq_len, dtype=torch.long) + 7).view(1, 1, seq_len).expand(3, 1, seq_len), None

    class AnnotatedWrapper(PreTrainedModel):
        config_class = SubBackboneConfig
        model: BaseBackbone

        def __init__(self, config):
            super().__init__(config)
            self.model = ConcreteSubBackbone(config)

        def get_rope_index(self, *args, **kwargs):
            return self.model.get_rope_index(*args, **kwargs)

    sub_mod_name = "transformers_modules.custom_annotated_subbackbone_test.modeling_sub"
    for cls_obj in (BaseBackbone, ConcreteSubBackbone, AnnotatedWrapper):
        cls_obj.__module__ = sub_mod_name
    sub_mod = SimpleNamespace(
        BaseBackbone=BaseBackbone,
        ConcreteSubBackbone=ConcreteSubBackbone,
        AnnotatedWrapper=AnnotatedWrapper,
    )
    monkeypatch.setitem(__import__("sys").modules, sub_mod_name, sub_mod)

    cfg_sub = SubBackboneConfig()
    cfg_sub.auto_map = {"AutoModelForImageTextToText": "modeling_sub.AnnotatedWrapper"}
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: cfg_sub)
    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, **kw: AnnotatedWrapper)

    proc_sub = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc_sub is not None
    pos_sub, _ = proc_sub.get_rope_index(torch.tensor([[1, 2, 3]]))
    torch.testing.assert_close(pos_sub[:, 0], torch.tensor([[7, 8, 9], [7, 8, 9], [7, 8, 9]]))

    # 3. Non-passthrough super() override (including single-return argument-mutating super() calls) cannot run on
    #    a Processor receiver via types.MethodType -> rejected cleanly without dropping argument transformations.
    class IncompatibleSuperModel(BaseBackbone):
        def get_rope_index(self, input_ids, **kwargs):
            pos, deltas = super().get_rope_index(input_ids, **kwargs)
            return pos + 1, deltas

    class OffsetMutatingSuperModel(BaseBackbone):
        def get_rope_index(self, input_ids, offset=0, **kwargs):
            return super().get_rope_index(input_ids, offset=7, **kwargs)

    IncompatibleSuperModel.__module__ = sub_mod_name
    OffsetMutatingSuperModel.__module__ = sub_mod_name
    for bad_cls in (IncompatibleSuperModel, OffsetMutatingSuperModel):
        monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, _c=bad_cls, **kw: _c)
        with pytest.warns(UserWarning, match="super\\(\\)-based get_rope_index override"):
            assert tok_mod.hf_processor(str(tmp_path), trust_remote_code=True) is None


def test_hf_processor_full_mro_init_scan_diamond_passthrough_and_1d_evidence(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest
    import transformers
    import transformers.dynamic_module_utils as dmu
    from transformers import PretrainedConfig, PreTrainedModel

    from verl.utils.tokenizer import tokenizer as tok_mod

    class CustomCfg(PretrainedConfig):
        model_type = "custom_mro_and_1d_evidence_test"

    class CustomVisionProc:
        def __init__(self):
            self.image_processor = type("Qwen2VLImageProcessorFast", (), {})()

    # 1. Child class annotates ``model: BaseBackbone`` without defining ``__init__``, while Parent ``__init__``
    #    assigns ``self.model = ConcreteBackbone(config)`` -> full-MRO Pass 1 must select ConcreteBackbone.
    class BaseBackbone(PreTrainedModel):
        config_class = CustomCfg

    class ConcreteBackbone(BaseBackbone):
        def get_rope_index(self, input_ids, **kwargs):
            del kwargs
            seq_len = input_ids.shape[-1]
            return (torch.arange(seq_len, dtype=torch.long) + 21).view(1, 1, seq_len).expand(3, 1, seq_len), None

    class ParentWrapper(PreTrainedModel):
        config_class = CustomCfg

        def __init__(self, config):
            super().__init__(config)
            self.model = ConcreteBackbone(config)

        def get_rope_index(self, input_ids, **kwargs):
            return self.model.get_rope_index(input_ids=input_ids, **kwargs)

    class ChildAnnotatedWrapper(ParentWrapper):
        model: BaseBackbone

    def _build_concrete(config):
        return ConcreteBackbone(config)

    class FactoryChildOverwritingParent(ParentWrapper):
        model: ConcreteBackbone

        def __init__(self, config):
            super().__init__(config)
            self.model = _build_concrete(config)

    mod_name = "transformers_modules.custom_mro_and_1d_evidence_test.modeling"
    for cls_obj in (BaseBackbone, ConcreteBackbone, ParentWrapper, ChildAnnotatedWrapper):
        cls_obj.__module__ = mod_name
    fake_mod = SimpleNamespace(
        BaseBackbone=BaseBackbone,
        ConcreteBackbone=ConcreteBackbone,
        ParentWrapper=ParentWrapper,
        ChildAnnotatedWrapper=ChildAnnotatedWrapper,
    )
    monkeypatch.setitem(__import__("sys").modules, mod_name, fake_mod)

    cfg = CustomCfg()
    cfg.architectures = ["ChildAnnotatedWrapper"]
    cfg.auto_map = {
        "AutoModel": "other_unused.BrokenUnusedModule",
        "AutoModelForImageTextToText": "modeling.ChildAnnotatedWrapper",
    }
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: CustomVisionProc())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: cfg)
    monkeypatch.setattr(
        dmu,
        "get_class_from_dynamic_module",
        lambda ref, *a, **kw: getattr(fake_mod, ref.rsplit(".", 1)[-1]),
    )

    proc = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc is not None
    pos, _ = proc.get_rope_index(torch.tensor([[1, 2]]))
    torch.testing.assert_close(pos[:, 0], torch.tensor([[21, 22], [21, 22], [21, 22]]))

    FactoryChildOverwritingParent.__module__ = mod_name
    fake_mod.FactoryChildOverwritingParent = FactoryChildOverwritingParent
    cfg.architectures = ["FactoryChildOverwritingParent"]
    cfg.auto_map = {"AutoModelForImageTextToText": "modeling.FactoryChildOverwritingParent"}
    proc_factory = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc_factory is not None
    pos_f, _ = proc_factory.get_rope_index(torch.tensor([[1, 2]]))
    torch.testing.assert_close(pos_f[:, 0], torch.tensor([[21, 22], [21, 22], [21, 22]]))

    # 2. Consecutive transparent super() passthroughs across cooperative MRO ``class M(A, B, Impl)`` where B
    #    does not inherit Impl -> root MRO traversal resolves Impl.
    class MixinA:
        def get_rope_index(self, *args, **kwargs):
            return super().get_rope_index(*args, **kwargs)

    class MixinB:
        def get_rope_index(self, *args, **kwargs):
            return super().get_rope_index(*args, **kwargs)

    class DiamondModel(MixinA, MixinB, ConcreteBackbone):
        pass

    DiamondModel.__module__ = mod_name
    fake_mod.DiamondModel = DiamondModel
    cfg.architectures = ["DiamondModel"]
    cfg.auto_map = {"AutoModelForImageTextToText": "modeling.DiamondModel"}
    proc_diamond = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc_diamond is not None
    pos_d, _ = proc_diamond.get_rope_index(torch.tensor([[1, 2]]))
    torch.testing.assert_close(pos_d[:, 0], torch.tensor([[21, 22], [21, 22], [21, 22]]))

    # 3. Unresolved task wrapper without get_rope_index (and no resolvable backbone) must NOT silently masquerade as 1D.
    class OpaqueWrapperForConditionalGeneration(PreTrainedModel):
        config_class = CustomCfg

    opaque_mod_name = "transformers_modules.custom_mro_and_1d_evidence_test.modeling_opaque"
    OpaqueWrapperForConditionalGeneration.__module__ = opaque_mod_name
    opaque_mod = SimpleNamespace(OpaqueWrapperForConditionalGeneration=OpaqueWrapperForConditionalGeneration)
    monkeypatch.setitem(__import__("sys").modules, opaque_mod_name, opaque_mod)
    cfg.architectures = ["OpaqueWrapperForConditionalGeneration"]
    cfg.auto_map = {"AutoModelForImageTextToText": "modeling_opaque.OpaqueWrapperForConditionalGeneration"}
    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, **kw: OpaqueWrapperForConditionalGeneration)
    with pytest.warns(UserWarning, match="Unable to verify RoPE positioning backbone"):
        assert tok_mod.hf_processor(str(tmp_path), trust_remote_code=True) is None

    # 4. Unannotated child factory write must NOT fall back to a stale parent annotation or same-module RoPE class.
    class AnnotatedParentWrapper(ParentWrapper):
        model: BaseBackbone

    class UnannotatedFactoryChild(AnnotatedParentWrapper):
        def __init__(self, config):
            super().__init__(config)
            self.model = _build_concrete(config)

    for cls_obj in (AnnotatedParentWrapper, UnannotatedFactoryChild):
        cls_obj.__module__ = mod_name
    fake_mod.AnnotatedParentWrapper = AnnotatedParentWrapper
    fake_mod.UnannotatedFactoryChild = UnannotatedFactoryChild
    cfg.architectures = ["UnannotatedFactoryChild"]
    cfg.auto_map = {"AutoModelForImageTextToText": "modeling.UnannotatedFactoryChild"}
    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, **kw: UnannotatedFactoryChild)
    with pytest.warns(UserWarning, match="Unable to unwrap delegating get_rope_index owner"):
        assert tok_mod.hf_processor(str(tmp_path), trust_remote_code=True) is None

    # 5. Keyword-only formal forwarding to a positional-only target parameter must be rejected for both
    #    delegated self.model.get_rope_index(...) and super().get_rope_index(...).
    class PosOnlyTargetBackbone(PreTrainedModel):
        config_class = CustomCfg

        def get_rope_index(self, input_ids, /, **kwargs):
            del kwargs
            seq_len = input_ids.shape[-1]
            return torch.zeros((3, 1, seq_len), dtype=torch.long), None

    class KwOnlyDelegatorToPosOnly(PreTrainedModel):
        config_class = CustomCfg

        def __init__(self, config):
            super().__init__(config)
            self.model = PosOnlyTargetBackbone(config)

        def get_rope_index(self, *, input_ids, **kwargs):
            return self.model.get_rope_index(input_ids=input_ids, **kwargs)

    class KwOnlySuperToPosOnly(PosOnlyTargetBackbone):
        def get_rope_index(self, *, input_ids, **kwargs):
            return super().get_rope_index(input_ids=input_ids, **kwargs)

    posonly_mod_name = "transformers_modules.custom_mro_and_1d_evidence_test.modeling_posonly"
    for cls_obj in (PosOnlyTargetBackbone, KwOnlyDelegatorToPosOnly, KwOnlySuperToPosOnly):
        cls_obj.__module__ = posonly_mod_name
    posonly_mod = SimpleNamespace(
        PosOnlyTargetBackbone=PosOnlyTargetBackbone,
        KwOnlyDelegatorToPosOnly=KwOnlyDelegatorToPosOnly,
        KwOnlySuperToPosOnly=KwOnlySuperToPosOnly,
    )
    monkeypatch.setitem(__import__("sys").modules, posonly_mod_name, posonly_mod)

    cfg.architectures = ["KwOnlyDelegatorToPosOnly"]
    cfg.auto_map = {"AutoModelForImageTextToText": "modeling_posonly.KwOnlyDelegatorToPosOnly"}
    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, **kw: KwOnlyDelegatorToPosOnly)
    with pytest.warns(UserWarning, match="Default-changing get_rope_index delegation"):
        assert tok_mod.hf_processor(str(tmp_path), trust_remote_code=True) is None

    cfg.architectures = ["KwOnlySuperToPosOnly"]
    cfg.auto_map = {"AutoModelForImageTextToText": "modeling_posonly.KwOnlySuperToPosOnly"}
    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, **kw: KwOnlySuperToPosOnly)
    with pytest.warns(UserWarning, match="super\\(\\)-based get_rope_index override"):
        assert tok_mod.hf_processor(str(tmp_path), trust_remote_code=True) is None
