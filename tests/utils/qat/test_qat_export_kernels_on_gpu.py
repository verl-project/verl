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

import pytest
import torch

pytest.importorskip("compressed_tensors")

from verl.utils.distributed.device import get_device_name, is_device_available  # noqa: E402
from verl.workers.config.model import resolve_fused_kernel_backend  # noqa: E402
from verl.workers.qat.compressed_tensors import (  # noqa: E402
    CompressedTensorsWeightQuantizer,
    _compress_weight,
    _compress_weight_with_compressed_tensors,
    _scheme_for_preset,
    _unpack_experts,
    build_compressed_tensors_config,
)

DEVICE_NAME = get_device_name()


def _is_qat_tilelang_supported() -> bool:
    if DEVICE_NAME not in ("cuda", "npu") or not is_device_available():
        return False
    if DEVICE_NAME == "cuda":
        return torch.cuda.get_device_capability()[0] >= 9
    return resolve_fused_kernel_backend("auto") == "tilelang"


pytestmark = pytest.mark.skipif(
    not _is_qat_tilelang_supported(),
    reason="TileLang FP8/FP4 export kernels need an SM90+ CUDA GPU or Ascend 950 NPU with TileLang",
)


@pytest.mark.parametrize(
    ("preset", "shape"),
    [
        ("FP8_BLOCK", (256, 256)),
    ],
)
def test_export_kernel_matches_compressed_tensors_bitwise(preset, shape):
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(1234)
    weight = torch.randn(shape, device=DEVICE_NAME, dtype=torch.bfloat16, generator=generator)
    weight[0].zero_()
    weight[1].mul_(1e-8)
    scheme = _scheme_for_preset(preset, ["Linear"])

    actual = _compress_weight(weight, scheme)
    expected = _compress_weight_with_compressed_tensors(weight, scheme)

    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key].shape == expected[key].shape
        assert actual[key].dtype == expected[key].dtype
        assert torch.equal(actual[key].view(torch.uint8), expected[key].view(torch.uint8))


@pytest.mark.parametrize(
    ("preset", "scale_name", "expected_scale_bytes"),
    [
        ("MXFP8", "weight_scale", (127, 127, 128, 129)),
        ("MXFP4", "weight_scale", (134, 134, 134, 135)),
    ],
)
def test_mx_export_kernel_uses_deepseek_rounding(preset, scale_name, expected_scale_bytes):
    weight = (
        torch.tensor((400.0, 448.0, 500.0, 1000.0), device=DEVICE_NAME, dtype=torch.bfloat16)
        .unsqueeze(-1)
        .expand(-1, 32)
        .contiguous()
    )
    scheme = _scheme_for_preset(preset, ["Linear"])

    actual = _compress_weight(weight, scheme)

    assert torch.equal(
        actual[scale_name].reshape(-1),
        torch.tensor(expected_scale_bytes, device=DEVICE_NAME, dtype=torch.uint8),
    )


def test_nvfp4_export_keeps_compressed_tensors_path(monkeypatch):
    weight = torch.randn((64, 64), device=DEVICE_NAME, dtype=torch.bfloat16)
    scheme = _scheme_for_preset("NVFP4", ["Linear"])
    if DEVICE_NAME == "npu":
        # compressed_tensors' FP4_E2M1_DATA.cast_to_fp4 is @torch.compile-decorated;
        # force eager on NPU so prior transfer_to_npu imports don't break Inductor.
        with torch.compiler.set_stance("force_eager"):
            expected = _compress_weight_with_compressed_tensors(weight, scheme)
    else:
        expected = _compress_weight_with_compressed_tensors(weight, scheme)
    calls = []

    def fallback(*args, **kwargs):
        calls.append(True)
        return expected

    monkeypatch.setattr("verl.workers.qat.compressed_tensors._compress_weight_with_compressed_tensors", fallback)

    actual = _compress_weight(weight, scheme)

    assert calls == [True]
    assert actual is expected


@pytest.mark.parametrize("preset", ["FP8_BLOCK", "MXFP8", "MXFP4"])
@pytest.mark.parametrize(
    ("projection", "shape"),
    [
        ("gate_up_proj", (2, 256, 256)),
        ("down_proj", (2, 256, 256)),
    ],
)
def test_packed_experts_use_one_group_quant_call_and_match_per_expert(monkeypatch, preset, projection, shape):
    config = build_compressed_tensors_config(
        linear=None,
        moe=preset,
        ignore=[],
        config_file=None,
    )
    quantizer = CompressedTensorsWeightQuantizer(config)
    name = f"model.layers.0.mlp.experts.{projection}"
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(1234)
    weight = torch.randn(shape, device=DEVICE_NAME, dtype=torch.bfloat16, generator=generator)
    scheme = quantizer._module_scheme("model.layers.0.mlp.experts.0.gate_proj")
    real_compress_weight = _compress_weight
    calls = []

    def record_compress_weight(tensor, scheme, **kwargs):
        calls.append(tensor.shape)
        return real_compress_weight(tensor, scheme, **kwargs)

    monkeypatch.setattr("verl.workers.qat.compressed_tensors._compress_weight", record_compress_weight)
    actual = dict(quantizer([(name, weight)]))
    assert calls == [torch.Size(shape)]

    expected = {}
    for weight_name, expert_weight in _unpack_experts(name, weight):
        prefix = weight_name[: -len("weight")]
        for key, value in real_compress_weight(expert_weight, scheme).items():
            expected[prefix + key] = value

    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key].shape == expected[key].shape
        assert actual[key].dtype == expected[key].dtype
        assert torch.equal(actual[key].view(torch.uint8), expected[key].view(torch.uint8))


@pytest.mark.parametrize("preset", ["FP8_BLOCK", "MXFP8", "MXFP4"])
@pytest.mark.parametrize(
    "name",
    [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "language_model.model.layers.0.block_sparse_moe.experts.0.w1.weight",
        "language_model.model.layers.0.block_sparse_moe.experts.0.w2.weight",
        "language_model.model.layers.0.block_sparse_moe.experts.0.w3.weight",
    ],
)
def test_per_expert_export_keeps_names_and_uses_moe_scheme(preset, name):
    config = build_compressed_tensors_config(
        linear=None,
        moe=preset,
        ignore=[],
        config_file=None,
    )
    quantizer = CompressedTensorsWeightQuantizer(config)
    weight = torch.randn((256, 256), device=DEVICE_NAME, dtype=torch.bfloat16)
    scheme = quantizer._module_scheme(name.removesuffix(".weight"))

    actual = dict(quantizer([(name, weight)]))
    expected = {name[: -len("weight")] + key: value for key, value in _compress_weight(weight, scheme).items()}

    assert actual.keys() == expected.keys()
    for key in actual:
        assert torch.equal(actual[key].view(torch.uint8), expected[key].view(torch.uint8))


def test_fused_expert_export_matches_non_mlp_moe_container():
    config = build_compressed_tensors_config(
        linear=None,
        moe="MXFP4",
        ignore=[],
        config_file=None,
    )
    quantizer = CompressedTensorsWeightQuantizer(config)
    name = "language_model.model.layers.0.block_sparse_moe.experts.down_proj"
    weight = torch.randn((2, 256, 256), device=DEVICE_NAME, dtype=torch.bfloat16)

    actual = dict(quantizer([(name, weight)]))

    assert set(actual) == {
        f"language_model.model.layers.0.block_sparse_moe.experts.{expert}.down_proj.{suffix}"
        for expert in range(2)
        for suffix in ("weight_packed", "weight_scale")
    }


def test_fp8_packed_gate_up_rejects_scale_block_crossing_projection():
    config = build_compressed_tensors_config(
        linear=None,
        moe="FP8_BLOCK",
        ignore=[],
        config_file=None,
    )
    quantizer = CompressedTensorsWeightQuantizer(config)
    name = "model.layers.0.mlp.experts.gate_up_proj"
    weight = torch.randn((2, 384, 256), device=DEVICE_NAME, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="must be divisible by FP8 block rows"):
        dict(quantizer([(name, weight)]))


def test_fp8_export_rejects_unaligned_weight_shape():
    scheme = _scheme_for_preset("FP8_BLOCK", ["Linear"])
    weight = torch.randn((130, 257), device=DEVICE_NAME, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="not divisible by block_shape"):
        _compress_weight(weight, scheme)


@pytest.mark.parametrize(
    ("block_shape", "scale_dtype", "scale_fmt", "shapes"),
    [
        ((1, 32), torch.float8_e8m0fnu, "ue8m0", [(4, 64, 256), (3, 17, 256)]),
        ((32, 32), torch.float8_e8m0fnu, "ue8m0", [(4, 64, 128), (3, 96, 128)]),
        ((128, 128), torch.float32, None, [(3, 256, 256), (2, 128, 256)]),
    ],
)
def test_fp8_grouped_quant_matches_single_bitwise(block_shape, scale_dtype, scale_fmt, shapes):
    from verl.workers.qat.kernel.fp8 import fp8_grouped_quant, fp8_quant

    generator = torch.Generator(device=DEVICE_NAME).manual_seed(4321)
    for num_groups, rows, cols in shapes:
        # Independent non-contiguous allocations (Megatron TEGroupedMLP layout)
        xs = [
            torch.randn((rows, cols), device=DEVICE_NAME, dtype=torch.bfloat16, generator=generator)
            for _ in range(num_groups)
        ]
        xs[0][0].zero_()
        qg, sg = fp8_grouped_quant(xs, block_shape, scale_dtype=scale_dtype, scale_fmt=scale_fmt)
        for i, x in enumerate(xs):
            q1, s1 = fp8_quant(x, block_shape, scale_dtype=scale_dtype, scale_fmt=scale_fmt)
            assert torch.equal(qg[i].view(torch.uint8), q1.view(torch.uint8))
            assert torch.equal(sg[i].view(torch.uint8), s1.view(torch.uint8))

    # Contiguous 3D stack views (VeOmni EP+FSDP layout via the same pointer-table grouped kernel)
    stack = torch.randn((4, shapes[0][1], shapes[0][2]), device=DEVICE_NAME, dtype=torch.bfloat16, generator=generator)
    views = [stack[i] for i in range(4)]
    qg, sg = fp8_grouped_quant(views, block_shape, scale_dtype=scale_dtype, scale_fmt=scale_fmt)
    for i, v in enumerate(views):
        q1, s1 = fp8_quant(v, block_shape, scale_dtype=scale_dtype, scale_fmt=scale_fmt)
        assert torch.equal(qg[i].view(torch.uint8), q1.view(torch.uint8))
        assert torch.equal(sg[i].view(torch.uint8), s1.view(torch.uint8))


@pytest.mark.parametrize(("dtype", "scale_divisor"), [(torch.bfloat16, 6.0), (torch.float32, 7.0)])
def test_fp4_grouped_quant_matches_single_bitwise(dtype, scale_divisor):
    from verl.workers.qat.kernel.fp4 import fp4_grouped_quant, fp4_quant

    generator = torch.Generator(device=DEVICE_NAME).manual_seed(9876)
    for num_groups, rows, cols in [(4, 64, 256), (3, 17, 256)]:
        xs = [
            torch.randn((rows, cols), device=DEVICE_NAME, dtype=dtype, generator=generator) for _ in range(num_groups)
        ]
        xs[0][0].zero_()
        qg, sg = fp4_grouped_quant(xs, scale_divisor=scale_divisor)
        for i, x in enumerate(xs):
            q1, s1 = fp4_quant(x, scale_divisor=scale_divisor)
            assert torch.equal(qg[i].view(torch.uint8), q1.view(torch.uint8))
            assert torch.equal(sg[i].view(torch.uint8), s1.view(torch.uint8))

    stack = torch.randn((4, 128, 256), device=DEVICE_NAME, dtype=dtype, generator=generator)
    views = [stack[e, lo:hi, :] for e in range(4) for (lo, hi) in ((0, 64), (64, 128))]
    qg, sg = fp4_grouped_quant(views, scale_divisor=scale_divisor)
    for i, v in enumerate(views):
        q1, s1 = fp4_quant(v, scale_divisor=scale_divisor)
        assert torch.equal(qg[i].view(torch.uint8), q1.view(torch.uint8))
        assert torch.equal(sg[i].view(torch.uint8), s1.view(torch.uint8))


@pytest.mark.parametrize("is_fp4", [True, False])
def test_quantize_shard_stream_grouped_on_accelerator(monkeypatch, is_fp4):
    from verl.workers.engine.spec import BlockPlacement, ShardSpec
    from verl.workers.qat import sharded_quant as sq
    from verl.workers.qat.sharded_quant import BlockQuantRecipe, quantize_shard_stream

    recipe = (
        BlockQuantRecipe(
            block_rows=1,
            block_cols=32,
            pack_factor=2,
            weight_dtype=torch.uint8,
            scale_dtype=torch.uint8,
            scale_fmt="ue8m0",
            weight_key="weight",
            scale_key="scale",
            is_fp4=True,
        )
        if is_fp4
        else BlockQuantRecipe(
            block_rows=32,
            block_cols=32,
            pack_factor=1,
            weight_dtype=torch.float8_e4m3fn,
            scale_dtype=torch.float8_e8m0fnu,
            scale_fmt="ue8m0",
            weight_key="weight",
            scale_key="scale",
            is_fp4=False,
        )
    )
    generator = torch.Generator(device=DEVICE_NAME).manual_seed(555)
    stream = [
        (
            f"layers.0.ffn.experts.{i}.w1.weight",
            torch.randn((64, 256), device=DEVICE_NAME, dtype=torch.bfloat16, generator=generator),
            ShardSpec(full_shape=(64, 256), place=BlockPlacement((64, 256), (0, 0), (64, 256)), contributes=True),
        )
        for i in range(6)
    ]

    calls = []
    real_group = sq.quantize_2d_tensor_group

    def _spy(tensors, rec):
        calls.append(len(tensors))
        return real_group(tensors, rec)

    monkeypatch.setattr(sq, "quantize_2d_tensor_group", _spy)
    grouped = list(quantize_shard_stream(stream, lambda _n, _s, _d: recipe))
    baseline = list(quantize_shard_stream(stream, lambda _n, _s, _d: recipe, max_group_shards=1))

    assert calls == [6]
    assert len(grouped) == len(baseline)
    for (gn, gt, _gs), (bn, bt, _bs) in zip(grouped, baseline, strict=True):
        assert gn == bn
        assert torch.equal(gt.view(torch.uint8), bt.view(torch.uint8))
