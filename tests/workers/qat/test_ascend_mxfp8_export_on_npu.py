# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-NPU check of the two W8A8 MXFP8 weight exporters."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(("backend", "scale_alg"), [("tilelang", 0), ("cann", 0), ("cann", 1)])
def test_mxfp8_refit(a5_npu, backend, scale_alg):
    import torch

    from verl.workers.config.rollout import RolloutQuantizationConfig
    from verl.workers.qat.compressed_tensors import dispatch_rollout_weight_quantizer

    quantization = RolloutQuantizationConfig(
        linear="mxfp8", moe="mxfp8", kernel_options={"impl_backend": backend, "scale_alg": scale_alg}
    )
    export = dispatch_rollout_weight_quantizer(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"), local_path=None),
        rollout_config=SimpleNamespace(name="vllm", quantization=quantization),
    )

    def check(prefix, x, out):
        if backend == "tilelang":
            from verl.workers.qat.kernel.fp8 import fp8_quant

            data, scale = fp8_quant(x, (1, 32), scale_dtype=torch.float8_e8m0fnu, scale_fmt="e8m0")
        else:
            data, scale = a5_npu.npu_dynamic_mx_quant(
                x.contiguous(), axis=-1, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=scale_alg
            )
            scale = scale.flatten(-2)[..., : x.size(-1) // 32]
        w, s = out.pop(prefix + ".weight"), out.pop(prefix + ".weight_scale")
        assert w.dtype == torch.float8_e4m3fn and s.dtype == torch.uint8
        assert torch.equal(w.view(torch.uint8), data.view(torch.uint8))
        assert torch.equal(s, scale.view(torch.uint8))

    dense = "model.layers.0.self_attn.q_proj"
    experts = "model.layers.0.mlp.experts"
    # Three groups per row test that the CANN scale padding never reaches the checkpoint.
    linear = torch.randn(65, 96, device="npu", dtype=torch.bfloat16)
    linear[0, :32] = 480  # RCEIL uses scale 2 while FLOOR uses 1.
    fused = torch.randn(2, 1536, 2048, device="npu", dtype=torch.bfloat16)
    for _ in range(2):
        out = dict(export([(dense + ".weight", linear), (experts + ".gate_up_proj", fused)]))
        scale = out[dense + ".weight_scale"]
        assert scale.shape == (65, 3)
        assert scale[0, 0].item() == (127 if backend == "cann" and scale_alg == 0 else 128)
        check(dense, linear, out)
        for i, expert in enumerate(fused):
            gate, up = expert.chunk(2)
            check(f"{experts}.{i}.gate_proj", gate, out)
            check(f"{experts}.{i}.up_proj", up, out)
        assert not out
        linear.neg_()
        fused.neg_()
