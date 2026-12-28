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


def test_compute_position_ids_synthesizes_required_mm_token_type_ids_and_handles_none():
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

    # 1. multi_modal_inputs=None and empty dict {} on text-only trajectories
    text_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    text_mask = torch.ones_like(text_ids)
    for empty_mm in (None, {}):
        pos_text = AgentLoopWorker._compute_position_ids(worker, text_ids, text_mask, empty_mm)
        assert pos_text.shape == (1, 4, 4)
        torch.testing.assert_close(captured["mm_token_type_ids"], torch.zeros_like(text_ids))

    # 2. Mixed image/video tokens + in-place pop of "mm_token_type_ids" from multi_modal_inputs
    mm_ids = torch.tensor([[1, 10, 10, 11, 2]], dtype=torch.long)
    mm_inputs = {
        "image_grid_thw": torch.tensor([[1, 1, 2]]),
        "video_grid_thw": torch.tensor([[1, 1, 1]]),
        "mm_token_type_ids": torch.tensor([[0, 1, 2, 0]]),
    }
    pos_mm = AgentLoopWorker._compute_position_ids(worker, mm_ids, torch.ones_like(mm_ids), mm_inputs)
    assert pos_mm.shape == (1, 4, 5)
    assert "mm_token_type_ids" not in mm_inputs
    torch.testing.assert_close(captured["mm_token_type_ids"], torch.tensor([[0, 1, 1, 2, 0]], dtype=torch.long))


def test_compute_position_ids_fails_fast_when_media_grid_lacks_token_id():
    import pytest

    class OpaqueMediaProcessor:
        def get_rope_index(
            self,
            input_ids,
            mm_token_type_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=None,
        ):
            del input_ids, image_grid_thw, video_grid_thw, attention_mask
            seq_len = mm_token_type_ids.shape[-1]
            return (mm_token_type_ids.unsqueeze(0).expand(3, 1, seq_len)).long(), None

    worker = type("Worker", (), {"processor": OpaqueMediaProcessor()})()
    ids = torch.tensor([[1, 99, 99, 2]], dtype=torch.long)
    mask = torch.ones_like(ids)

    # 1. Media grid present without mm_token_type_ids or resolvable token ID -> fail fast instead of silent 1D zeros
    with pytest.raises(ValueError, match="image_token_id"):
        AgentLoopWorker._compute_position_ids(worker, ids, mask, {"image_grid_thw": torch.tensor([[1, 1, 2]])})
    with pytest.raises(ValueError, match="video_token_id"):
        AgentLoopWorker._compute_position_ids(worker, ids, mask, {"video_grid_thw": torch.tensor([[1, 1, 2]])})

    class HookGridOpaqueProcessor(OpaqueMediaProcessor):
        def get_rope_index_kwargs(self, multi_modal_inputs):
            return {"image_grid_thw": multi_modal_inputs.get("hook_grid")}

    hook_grid_worker = type("Worker", (), {"processor": HookGridOpaqueProcessor()})()
    with pytest.raises(ValueError, match="image_token_id"):
        AgentLoopWorker._compute_position_ids(hook_grid_worker, ids, mask, {"hook_grid": torch.tensor([[1, 1, 2]])})

    # 2. Optional mm_token_type_ids=None or **kwargs without popped IDs does NOT force synthesis on grid-only processors
    class GridOnlyVarKwargsProcessor:
        def get_rope_index(self, input_ids, **kwargs):
            assert "mm_token_type_ids" not in kwargs
            assert kwargs["image_grid_thw"] is not None
            seq_len = input_ids.shape[-1]
            return torch.arange(seq_len, device=input_ids.device).view(1, 1, seq_len).expand(3, 1, seq_len), None

    grid_only_worker = type("Worker", (), {"processor": GridOnlyVarKwargsProcessor()})()
    grid_pos = AgentLoopWorker._compute_position_ids(
        grid_only_worker, ids, mask, {"image_grid_thw": torch.tensor([[1, 1, 2]])}
    )
    assert grid_pos.shape == (1, 4, 4)

    # 3. Pre-aligned mm_token_type_ids supplied by custom processor is preserved (even when only one modality ID exists)
    aligned = torch.tensor([[0, 1, 1, 0]], dtype=torch.long)
    pos = AgentLoopWorker._compute_position_ids(
        worker,
        ids,
        mask,
        {"image_grid_thw": torch.tensor([[1, 1, 2]]), "mm_token_type_ids": aligned},
    )
    torch.testing.assert_close(pos[:, 1:], aligned.unsqueeze(1).expand(1, 3, 4))

    class PartialTokenIdProcessor(OpaqueMediaProcessor):
        image_token_id = 10  # video_token_id intentionally missing

    partial_worker = type("Worker", (), {"processor": PartialTokenIdProcessor()})()
    aligned_video = torch.tensor([[0, 2, 2, 0]], dtype=torch.long)
    pos_video = AgentLoopWorker._compute_position_ids(
        partial_worker,
        ids,
        mask,
        {"video_grid_thw": torch.tensor([[1, 1, 2]]), "mm_token_type_ids": aligned_video},
    )
    torch.testing.assert_close(pos_video[:, 1:], aligned_video.unsqueeze(1).expand(1, 3, 4))


def test_register_hf_processor_hook_and_staticmethod_binding(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import transformers

    from verl.utils.tokenizer import register_hf_processor
    from verl.utils.tokenizer import tokenizer as tok_mod

    monkeypatch.setattr(tok_mod, "_HF_PROCESSOR_HOOKS", {})

    class CustomRopeModel:
        def get_rope_index(self, input_ids, mm_token_type_ids, **kwargs):
            del mm_token_type_ids, kwargs
            assert self.config.model_type == "custom_qwen_derived_vlm"
            seq_len = input_ids.shape[-1]
            return (torch.arange(seq_len, dtype=torch.long) + 50).view(1, 1, seq_len).expand(3, 1, seq_len), None

        @staticmethod
        def get_vision_position_ids(start_idx: int, length: int) -> torch.Tensor:
            return torch.arange(start_idx, start_idx + length, dtype=torch.long)

    # 1. model_type hook overrides built-in Qwen3VLProcessor default (even for falsy callable objects)
    class FalsyModelHook:
        def __bool__(self) -> bool:
            return False

        def __call__(self, _proc, _cfg):
            return CustomRopeModel

    register_hf_processor("custom_qwen_derived_vlm", FalsyModelHook())
    Qwen3VLProcessorStub = type("Qwen3VLProcessor", (), {})
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: Qwen3VLProcessorStub())
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(model_type="custom_qwen_derived_vlm", vision_config={"depth": 2}),
    )

    proc = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc is not None
    vis_pos, _ = proc.get_rope_index(torch.tensor([[1, 2, 3]]), torch.zeros((1, 3), dtype=torch.long))
    torch.testing.assert_close(vis_pos[:, 0], torch.tensor([[50, 51, 52], [50, 51, 52], [50, 51, 52]]))
    torch.testing.assert_close(proc.get_vision_position_ids(10, 3), torch.tensor([10, 11, 12]))

    # 2. 1D-RoPE custom VLM hook returning None leaves get_rope_index unbound even when vision_config is present
    @register_hf_processor("Custom1DVLMProcessor")
    def _setup_1d_vlm(processor, _config):
        processor.custom_ready = True
        return None

    Custom1DVLMProcessor = type("Custom1DVLMProcessor", (), {})
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: Custom1DVLMProcessor())
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(model_type="custom_1d_vlm", vision_config={"depth": 4}),
    )
    proc_1d = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc_1d is not None and proc_1d.custom_ready is True
    assert not hasattr(proc_1d, "get_rope_index")

    # 3. Custom processor defining get_rope_index natively on the processor class passes through without a hook
    SelfContainedProcessor = type(
        "SelfContainedProcessor",
        (),
        {"get_rope_index": lambda self, input_ids, **_kw: (torch.zeros((3, 1, input_ids.shape[-1])), None)},
    )
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: SelfContainedProcessor())
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(model_type="self_contained_vlm"),
    )
    proc_self = tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)
    assert proc_self is not None and callable(proc_self.get_rope_index)

    # 4. Invalid return type or failure in an explicitly registered hook propagates instead of returning None
    import pytest

    register_hf_processor("self_contained_vlm", lambda _proc, _cfg: "not_a_type")
    with pytest.raises(TypeError, match="hf_processor hook must return a model class or None"):
        tok_mod.hf_processor(str(tmp_path), trust_remote_code=True)


def test_compute_position_ids_popped_mm_token_type_ids_respects_signature():
    """Supplied mm_token_type_ids must still be popped in-place, but only forwarded if get_rope_index accepts it."""
    input_ids = torch.tensor([[11, 22, 33]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    class _NoMmTokenTypeIdsProcessor:
        def get_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
            del image_grid_thw, video_grid_thw, attention_mask
            seq_len = input_ids.shape[-1]
            return torch.arange(seq_len, device=input_ids.device).view(1, 1, seq_len).expand(3, 1, seq_len), None

    worker_no_mm = type("Worker", (), {"processor": _NoMmTokenTypeIdsProcessor()})()
    mm_inputs_no_mm = {"mm_token_type_ids": torch.tensor([[0, 1, 0]], dtype=torch.long)}
    pos_no_mm = AgentLoopWorker._compute_position_ids(
        worker_no_mm, input_ids, attention_mask, multi_modal_inputs=mm_inputs_no_mm
    )
    assert "mm_token_type_ids" not in mm_inputs_no_mm
    assert pos_no_mm.shape == (1, 4, 3)

    captured_kwargs = {}

    class _VarKwargsProcessor:
        def get_rope_index(self, input_ids, **kwargs):
            captured_kwargs.update(kwargs)
            seq_len = input_ids.shape[-1]
            return torch.arange(seq_len, device=input_ids.device).view(1, 1, seq_len).expand(3, 1, seq_len), None

    worker_var_kw = type("Worker", (), {"processor": _VarKwargsProcessor()})()
    mm_inputs_var_kw = {"mm_token_type_ids": torch.tensor([[0, 1, 0]], dtype=torch.long)}
    pos_var_kw = AgentLoopWorker._compute_position_ids(
        worker_var_kw, input_ids, attention_mask, multi_modal_inputs=mm_inputs_var_kw
    )
    assert "mm_token_type_ids" not in mm_inputs_var_kw
    assert torch.equal(captured_kwargs["mm_token_type_ids"], torch.tensor([[0, 1, 0]], dtype=torch.long))
    assert pos_var_kw.shape == (1, 4, 3)
