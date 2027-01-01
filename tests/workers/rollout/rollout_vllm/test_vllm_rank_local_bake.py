# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""``RankLocalBakeSource`` & ``WeightInstaller`` on a real vLLM TP engine with dense Qwen3/Qwen2.

1. Every TP rank's ``RankLocalBakeSource.layout_boxes()`` matches ``qwen3_tp_boxes`` on all sliced
   parameters.
2. Inside ``_weight_reload_context()``, after zeroing every parameter, feeding only each rank's
   ``layout_boxes()`` slices (and full tensors for unsliced params) through ``WeightInstaller``
   restores every parameter bit-exact.

    RANK_LOCAL_TEST_MODEL=<Qwen3 or Qwen2 snapshot dir> RANK_LOCAL_TEST_TP=4 \
        pytest -s tests/workers/rollout/rollout_vllm/test_vllm_rank_local_bake.py
"""

import os

import pytest
import torch

MODEL = os.path.expanduser(os.getenv("RANK_LOCAL_TEST_MODEL", "~/models/Qwen/Qwen3-0.6B"))
TP = int(os.getenv("RANK_LOCAL_TEST_TP", "2"))

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < TP or not os.path.isdir(MODEL), reason=f"needs {TP} GPUs and {MODEL}"
)


def test_rank_local_bake_source_and_installer(monkeypatch):
    from transformers import AutoConfig
    from vllm import LLM

    from tests.checkpoint_engine.test_utils import qwen3_tp_boxes

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # collective_rpc with a function
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")  # enable in-place direct reload on vLLM >= 0.34
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=TP,
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=0.5,
        max_model_len=1024,
        worker_extension_cls="verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension",
    )

    def inspect_and_reload(self, model_path):  # runs in every vLLM worker
        import glob

        from safetensors import safe_open
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        from verl.checkpoint_engine.sharded_p2p.installer import WeightInstaller
        from verl.checkpoint_engine.sharded_p2p.layout import WHOLE, Segment
        from verl.workers.rollout.vllm.utils.box_source import select_box_source

        model = self.model_runner.model
        vllm_config = self.model_runner.vllm_config
        tp_rank = get_tensor_model_parallel_rank()
        device = next(model.parameters()).device

        shapes = {}
        dtypes = {}
        for f in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
            with safe_open(f, framework="pt", device="cpu") as st:
                for k in st.keys():
                    t = st.get_tensor(k)
                    shapes[k] = tuple(t.shape)
                    dtypes[k] = torch.bfloat16

        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        for p in model.parameters():
            p.data.zero_()

        with self._weight_reload_context():
            source = select_box_source(model, shapes, vllm_config, prefer="rank_local_bake", dtypes=dtypes)
            boxes = source.layout_boxes() or {}
            installer = WeightInstaller(
                source,
                device=device,
                on_fallback=lambda batch: self._update_weights(batch, peft_config=None, base_sync_done=False),
            )
            for f in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
                with safe_open(f, framework="pt", device=str(device)) as st:
                    for k in st.keys():
                        t = st.get_tensor(k).to(torch.bfloat16)
                        global_shape = tuple(t.shape)
                        spec = boxes.get(k, WHOLE)
                        if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], tuple):
                            if spec[0] and isinstance(spec[0][0], tuple):
                                offset, shape = spec[0]
                            else:
                                offset, shape = spec
                            sub = t[tuple(slice(o, o + s) for o, s in zip(offset, shape, strict=True))].contiguous()
                        else:
                            offset, shape = (0,) * t.ndim, global_shape
                            sub = t.contiguous()
                        raw = sub.view(torch.uint8).reshape(-1)
                        seg = Segment(
                            name=k,
                            global_shape=global_shape,
                            dtype=torch.bfloat16,
                            offset=offset,
                            shape=shape,
                            start=0,
                        )
                        installer.install_segments(raw, [seg])
            metrics = installer.finish()

        mismatches = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
        single_boxes = {}
        for k, v in boxes.items():
            if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], tuple):
                single_boxes[k] = v[0] if (v[0] and isinstance(v[0][0], tuple)) else v
        return {
            "tp_rank": tp_rank,
            "source_name": source.name,
            "boxes": single_boxes,
            "metrics": metrics,
            "mismatches": mismatches,
        }

    results = llm.collective_rpc(inspect_and_reload, args=(MODEL,))
    hf_config = AutoConfig.from_pretrained(MODEL)
    for r, res in enumerate(results):
        assert res["tp_rank"] == r
        assert res["source_name"] == "rank_local_bake"
        assert res["mismatches"] == [], f"rank {r} mismatches: {res['mismatches'][:5]}"
        assert res["metrics"]["boxed_names"] > 0
        ref = qwen3_tp_boxes(hf_config, TP, r)
        # Strict sub-boxes from RankLocalBakeSource must match qwen3_tp_boxes (tied lm_head may be absent)
        strict_boxes = {k: (tuple(v[0]), tuple(v[1])) for k, v in res["boxes"].items() if k in ref}
        assert set(ref) - set(strict_boxes) <= {"lm_head.weight"}, sorted(set(ref) - set(strict_boxes))[:5]
        assert strict_boxes == {k: ref[k] for k in strict_boxes}
