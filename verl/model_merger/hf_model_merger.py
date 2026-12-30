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

import copy
from collections.abc import Iterator

import torch
from accelerate import init_empty_weights

from verl.workers.qat.offline_export import inspect_hf_checkpoint_keys, iter_hf_safetensors

from .base_model_merger import BaseModelMerger, collect_dtype_preserved_names
from .fsdp_model_merger import _map_internal_keys_to_hf


class HFModelMerger(BaseModelMerger):
    """Stream an existing HuggingFace checkpoint for dtype conversion, validation, or direct quantization."""

    def _build_meta_model_and_key_sets(self) -> tuple[torch.nn.Module | None, set[str], set[str]]:
        """Construct a weightless meta model and compute tied-alias and dtype-preserved key sets."""
        meta_model: torch.nn.Module | None = None
        try:
            auto_model_class = self.get_transformers_auto_model_class()
            with init_empty_weights():
                meta_model = auto_model_class.from_config(
                    copy.deepcopy(self.model_config),
                    torch_dtype=self.export_dtype,
                    trust_remote_code=self.config.trust_remote_code,
                )
        except Exception:
            meta_model = None

        if meta_model is not None:
            preserved_names = collect_dtype_preserved_names(
                meta_model,
                export_dtype=self.export_dtype,
                canonical_hf_keys=True,
            )
            self._dtype_preserved_names = set(preserved_names)
        else:
            preserved_names = self.get_dtype_preserved_names()

        tied_aliases: set[str] = set()
        tie_word_embeddings = bool(
            getattr(self.model_config, "tie_word_embeddings", False)
            or getattr(getattr(self.model_config, "text_config", None), "tie_word_embeddings", False)
        )
        if tie_word_embeddings and meta_model is not None:
            available_keys = inspect_hf_checkpoint_keys(self.config.local_dir) if self.config.local_dir else set()
            meta_model.tie_weights()
            canonical_by_id: dict[int, str] = {}
            for name, param in meta_model.named_parameters(remove_duplicate=False):
                pid = id(param)
                if pid not in canonical_by_id:
                    canonical_by_id[pid] = name
                else:
                    canon_name = canonical_by_id[pid]
                    canon_hf = _map_internal_keys_to_hf(meta_model, {canon_name})
                    canon_present = (
                        not available_keys or canon_name in available_keys or bool(canon_hf & available_keys)
                    )
                    if canon_present:
                        tied_aliases.update(_map_internal_keys_to_hf(meta_model, {name}))
                    else:
                        canonical_by_id[pid] = name

        return meta_model, tied_aliases, preserved_names

    def iter_hf_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield tensors lazily in on-disk precision from ``self.config.local_dir`` (dropping tied aliases)."""
        _, tied_aliases, _ = self._build_meta_model_and_key_sets()
        for name, tensor in iter_hf_safetensors(self.config.local_dir):
            if name not in tied_aliases:
                yield name, tensor

    def merge_and_save(self) -> None:
        """Re-export ``local_dir`` in ``self.export_dtype`` or validate against ``test_hf_dir``."""
        if self.config.operation == "merge":
            meta_model, tied_aliases, preserved_names = self._build_meta_model_and_key_sets()
            self.save_streamed_hf_model_and_tokenizer(
                iter_hf_safetensors(self.config.local_dir),
                model=meta_model,
                tied_aliases=tied_aliases,
                preserved_names=preserved_names,
            )
            if self.config.hf_upload:
                self.upload_to_huggingface()
            return

        if self.config.operation == "test":
            assert self.config.test_hf_dir is not None
            target_dtype = self.export_dtype
            _, tied_aliases, preserved_names = self._build_meta_model_and_key_sets()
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
            missing = set(ref_tensors) - seen - tied_aliases
            if missing:
                raise AssertionError(f"Unexpected extra keys in {self.config.test_hf_dir}: {sorted(missing)[:10]}")
            return

        raise ValueError(f"Unknown operation: {self.config.operation}")

    def cleanup(self) -> None:
        """No distributed resources to clean up for standalone HF safetensors streaming."""
