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
"""CPU unit tests for the vLLM-compatible ``sparse_disk/2`` bitwise-XOR + SDZ1 delta codec."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from verl.checkpoint_engine.delta_sync.sparse_disk_v2 import (
    DeltaDiffStats,
    apply_patch_file_to_state,
    compute_tensor_digests_parallel,
    diff_sparse_patches,
    encode_sparse_patches_bytes,
    encode_sparse_patches_to_file,
    has_zstd,
    open_patch_file,
    patch_file,
    save_sparse_patches,
    tensor_sha256,
)


def _state_digests(state: dict[str, torch.Tensor]) -> dict[str, str]:
    return {k: tensor_sha256(v) for k, v in state.items()}


def test_sparse_disk_v2_xor_multi_step_bit_exact_and_fencing(tmp_path: Path) -> None:
    torch.manual_seed(20260418)
    base: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.qkv_proj.weight": torch.randn(96, 32, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_up_proj.weight": torch.randn(128, 32, dtype=torch.float16),
        "model.layers.0.linear_attn.A_log": torch.randn(16, dtype=torch.float32),
        "model.layers.0.quant.scale": torch.randn(32, 32, dtype=torch.float32).to(torch.float8_e4m3fn),
        "model.empty_buffer": torch.empty(0, dtype=torch.bfloat16),
        "vision_tower.frozen.weight": torch.randn(16, 16, dtype=torch.bfloat16),
    }
    base["model.layers.0.linear_attn.A_log"][0] = -0.0
    base["model.layers.0.linear_attn.A_log"][1] = float("nan")

    parallel_digests = compute_tensor_digests_parallel(list(base.items()), max_workers=4)
    assert parallel_digests == {k: v for k, v in _state_digests(base).items() if base[k].numel() > 0}

    receiver = {k: v.clone() for k, v in base.items()}
    cur = {k: v.clone() for k, v in base.items()}

    codecs: list[str] = ["zlib", "none"]
    if has_zstd():
        codecs.insert(0, "zstd")

    for step, codec in enumerate(codecs, start=1):
        nxt = {k: v.clone() for k, v in cur.items()}
        nxt["model.layers.0.self_attn.qkv_proj.weight"][step, :4] += 0.125 * step
        nxt["model.layers.0.mlp.gate_up_proj.weight"] += 1e-3 * step
        nxt["model.layers.0.linear_attn.A_log"][0] = +0.0 if step % 2 == 1 else -0.0
        nxt["model.layers.0.quant.scale"] = (torch.randn(32, 32, dtype=torch.float32) * 0.1 + step * 0.01).to(
            torch.float8_e4m3fn
        )

        stats = DeltaDiffStats()
        patches, base_sha, target_sha = diff_sparse_patches(
            cur,
            nxt,
            mode="xor",
            block_bytes=32,
            frozen_prefixes=("vision_tower.",),
            dense_fallback=True,
            dense_fallback_ratio=0.04 if codec != "none" else None,
            known_base_digests=_state_digests(cur),
            stats=stats,
        )
        assert stats.frozen_tensors == 1
        assert stats.changed_tensors == 4

        p_path = patch_file(tmp_path, step)
        nbytes, sha_hex = encode_sparse_patches_to_file(
            patches,
            p_path,
            mode="xor",
            compression=codec,  # type: ignore[arg-type]
            base_sha256=base_sha,
            target_sha256=target_sha,
        )
        raw_bytes = p_path.read_bytes()
        assert len(raw_bytes) == nbytes
        assert hashlib.sha256(raw_bytes).hexdigest() == sha_hex

        wire_bytes = encode_sparse_patches_bytes(
            patches,
            mode="xor",
            compression=codec,  # type: ignore[arg-type]
            base_sha256=base_sha,
            target_sha256=target_sha,
        )
        assert len(wire_bytes) > 0

        res = apply_patch_file_to_state(receiver, p_path, verify_sha256=True, frozen_prefixes=("vision_tower.",))
        assert res["mode"] == "xor"
        assert _state_digests(receiver) == _state_digests(nxt)
        cur = nxt

    # Fail-closed base SHA-256 mismatch leaves receiver completely untouched
    before_corrupt = _state_digests(receiver)
    receiver["model.layers.0.self_attn.qkv_proj.weight"][0, 0] += 1.0
    corrupted_digests = _state_digests(receiver)
    assert corrupted_digests != before_corrupt
    with pytest.raises(ValueError, match="base SHA256 mismatch"):
        apply_patch_file_to_state(receiver, patch_file(tmp_path, len(codecs)), verify_sha256=True)
    assert _state_digests(receiver) == corrupted_digests


def test_sparse_disk_v1_compat_save_guard_and_invalid_index_dtype(tmp_path: Path) -> None:
    base = {"w": torch.arange(32, dtype=torch.float32)}
    target = {"w": base["w"] + 2.0}
    patches, _, _ = diff_sparse_patches(base, target, mode="replace", dense_fallback=False, compute_digests=False)

    saved = save_sparse_patches(patches, tmp_path, 1, mode="replace", compression="none")
    with open_patch_file(saved) as sf:
        assert (sf.metadata() or {}).get("format") == "sparse_disk/1"
    with pytest.raises(FileExistsError):
        save_sparse_patches(patches, tmp_path, 1, mode="replace", compression="none")

    recv = {"w": base["w"].clone()}
    res = apply_patch_file_to_state(recv, saved, verify_sha256=False)
    assert res["format"] == "sparse_disk/1"
    assert torch.equal(recv["w"], target["w"])

    # Reference reader must reject non-integer sparse index tensors instead of truncating floats
    bad_patch = tmp_path / "bad_float_idx.safetensors"
    save_file(
        {
            "0.indices": torch.tensor([0.5], dtype=torch.float32),
            "0.values": torch.tensor([99.0], dtype=torch.float32),
        },
        str(bad_patch),
        metadata={
            "format": "sparse_disk/1",
            "patches": json.dumps([{"name": "w", "shape": [32], "group": 0, "count": 1}]),
        },
    )
    untouched = recv["w"].clone()
    with pytest.raises(ValueError, match="Unsupported sparse index dtype"):
        apply_patch_file_to_state(recv, bad_patch, verify_sha256=False)
    assert torch.equal(recv["w"], untouched)
