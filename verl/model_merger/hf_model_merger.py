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
"""HuggingFace safetensors backend for ``verl.model_merger`` (re-casting or offline quantization)."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from verl.workers.qat.offline_export import iter_hf_safetensors

from .base_model_merger import BaseModelMerger


class HFModelMerger(BaseModelMerger):
    """Stream an existing HuggingFace checkpoint for dtype conversion, validation, or direct quantization."""

    def iter_hf_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield tensors lazily in their on-disk precision from ``self.config.local_dir``."""
        return iter_hf_safetensors(self.config.local_dir)

    def merge_and_save(self) -> None:
        """Re-export ``local_dir`` in ``self.export_dtype`` or validate against ``test_hf_dir``."""
        if self.config.operation == "merge":
            preserved_names = self.get_dtype_preserved_names()
            self.save_streamed_hf_model_and_tokenizer(self.iter_hf_tensors(), preserved_names=preserved_names)
            if self.config.hf_upload:
                self.upload_to_huggingface()
            return

        if self.config.operation == "test":
            assert self.config.test_hf_dir is not None
            target_dtype = self.export_dtype
            preserved_names = self.get_dtype_preserved_names()
            ref_tensors = dict(iter_hf_safetensors(self.config.test_hf_dir))
            seen: set[str] = set()
            for name, tensor in self.iter_hf_tensors():
                if name not in ref_tensors:
                    raise AssertionError(f"Key {name!r} missing from test_hf_dir {self.config.test_hf_dir}")
                seen.add(name)
                expected = (
                    tensor.to(target_dtype) if (tensor.is_floating_point() and name not in preserved_names) else tensor
                )
                ref = ref_tensors[name]
                assert ref.dtype == expected.dtype, f"Dtype mismatch for {name}: {ref.dtype} != {expected.dtype}"
                torch.testing.assert_close(ref, expected, atol=1e-6, rtol=1e-5)
            missing = set(ref_tensors) - seen
            if missing:
                raise AssertionError(f"Unexpected extra keys in {self.config.test_hf_dir}: {sorted(missing)[:10]}")
            return

        raise ValueError(f"Unknown operation: {self.config.operation}")

    def cleanup(self) -> None:
        """No distributed resources to clean up for standalone HF safetensors streaming."""
