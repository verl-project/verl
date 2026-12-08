# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Export MCore distributed checkpoints through Megatron-Bridge."""

from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import init_empty_weights

from verl.workers.engine.megatron.models.bridge import AutoBridge
from verl.workers.engine.megatron.models.bridge_checkpoint import (
    build_conversion_model,
    build_conversion_optimizer,
    compare_hf_weights,
    export_fp32_master_hf_weights,
    get_dynamic_pipeline_shards,  # noqa: F401 (compatibility for existing callers)
    initialize_conversion,
    inspect_optimizer_dist_checkpoint,
    load_conversion_checkpoint,
    load_optimizer_master_weights,
    resolve_optimizer_conversion_parallelism,
)

from .base_model_merger import BaseModelMerger, ModelMergerConfig
from .output_validation import validate_hf_model_output


def _has_hf_weight_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(
        (directory / candidate).is_file()
        for candidate in (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
    )


class MegatronModelMerger(BaseModelMerger):
    """Load a verl model checkpoint and delegate architecture mappings to Bridge."""

    def __init__(self, config: ModelMergerConfig, *, reconstruct_fp32_master: bool | None = None):
        super().__init__(config)
        self._reconstruct_fp32_master = (
            (self.export_dtype != torch.bfloat16) if reconstruct_fp32_master is None else bool(reconstruct_fp32_master)
        )
        self._optim_spec = (
            inspect_optimizer_dist_checkpoint(config.local_dir) if self._reconstruct_fp32_master else None
        )
        self._checkpoint_loaded = False

        initialize_conversion()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        hf_config = deepcopy(self.model_config)
        if config.is_value_model:
            # Bridge builds the backbone as a causal LM; the engine's standard
            # pre-wrap hook replaces its output layer with a scalar value head.
            hf_config.architectures = [
                name.replace("ForTokenClassification", "ForCausalLM") for name in hf_config.architectures
            ]
            hf_config.tie_word_embeddings = False
        if config.tie_word_embedding and not config.is_value_model:
            hf_config.tie_word_embeddings = True
            if hasattr(hf_config, "text_config"):
                hf_config.text_config.tie_word_embeddings = True
        if config.operation == "test" and not config.is_value_model:
            # The reference checkpoint owns its on-disk expert layout, which may
            # differ from the layout used by the installed Transformers version.
            self.bridge = AutoBridge.from_hf_pretrained(config.test_hf_dir, trust_remote_code=config.trust_remote_code)
        elif config.is_value_model:
            self.bridge = AutoBridge.from_hf_config(hf_config)
        else:
            # A config alone does not describe packed/per-expert HF weight keys.
            # Give Bridge a weightless HF model so it exports the layout expected
            # by the installed Transformers implementation, without requiring the
            # original pretrained weights or allocating a second full model.
            meta_dtype = torch.float32 if self._reconstruct_fp32_master else torch.bfloat16
            self.bridge = AutoBridge.from_hf_pretrained(
                config.hf_model_config_path, trust_remote_code=config.trust_remote_code, device="meta"
            )
            self.bridge.hf_pretrained.config = hf_config
            with init_empty_weights():
                self.bridge.hf_pretrained.model = self.get_transformers_auto_model_class().from_config(
                    hf_config, dtype=meta_dtype, trust_remote_code=config.trust_remote_code
                )
        self.bridge.hf_model_id = config.hf_model_config_path
        self.bridge.trust_remote_code = config.trust_remote_code

        if self._reconstruct_fp32_master:
            assert self._optim_spec is not None
            parallel_cfg = resolve_optimizer_conversion_parallelism(self._optim_spec, self.world_size)
            self.models = build_conversion_model(
                self.bridge,
                parallel_cfg["pp_size"],
                ep_size=parallel_cfg["ep_size"],
                use_cpu_initialization=config.use_cpu_initialization,
                is_value_model=config.is_value_model,
                tp_size=parallel_cfg["tp_size"],
                etp_size=parallel_cfg["etp_size"],
                vpp_size=parallel_cfg["vpp_size"],
                sequence_parallel=parallel_cfg["sequence_parallel"],
                bf16=parallel_cfg["bf16"],
                fp16=parallel_cfg["fp16"],
                wrap_with_ddp=True,
                use_distributed_optimizer=self._optim_spec.use_distributed_optimizer,
                first_stage_layers=parallel_cfg["first_stage_layers"],
                last_stage_layers=parallel_cfg["last_stage_layers"],
            )
            self.optimizer = build_conversion_optimizer(
                self.models,
                use_distributed_optimizer=self._optim_spec.use_distributed_optimizer,
                bf16=parallel_cfg["bf16"],
                fp16=parallel_cfg["fp16"],
            )
        else:
            self.models = build_conversion_model(
                self.bridge,
                self.world_size,
                use_cpu_initialization=config.use_cpu_initialization,
                is_value_model=config.is_value_model,
            )
            self.optimizer = None

        if config.operation == "merge" and not config.is_value_model:
            hf_keys = set(self.bridge.hf_pretrained.state.keys())
            tasks = self.bridge.get_conversion_tasks(self.models)
            mapped_keys = set()
            for task in tasks:
                if task is None:
                    continue
                names = task.mapping.hf_param
                mapped_keys.update([names] if isinstance(names, str) else names.values())
            if mapped_keys - hf_keys:
                # Older Bridges may export the legacy HF layout, which
                # Transformers converts while loading (e.g. individual experts).
                # Do not let the meta state filter those conversion tasks out.
                print("Bridge mappings use a legacy HF layout; exporting with config-only mappings", flush=True)
                self.bridge = AutoBridge.from_hf_config(hf_config)
                self.bridge.hf_model_id = config.hf_model_config_path
                self.bridge.trust_remote_code = config.trust_remote_code

    def _ensure_checkpoint_loaded(self) -> None:
        if self._checkpoint_loaded:
            return
        local_dir = Path(self.config.local_dir)
        model_dist_ckpt = local_dir / "model" / "dist_ckpt"
        if not self._reconstruct_fp32_master:
            load_conversion_checkpoint(self.models, model_dist_ckpt)
        else:
            assert self._optim_spec is not None and self.optimizer is not None
            if (model_dist_ckpt / ".metadata").is_file():
                load_conversion_checkpoint(self.models, model_dist_ckpt)
            else:
                hf_ckpt = local_dir / "model" / "huggingface"
                base_hf = Path(self.config.base_model_path) if self.config.base_model_path else None
                source_hf = (
                    hf_ckpt
                    if _has_hf_weight_files(hf_ckpt)
                    else (base_hf if base_hf is not None and _has_hf_weight_files(base_hf) else None)
                )
                if source_hf is not None:
                    allowed_mismatched = ["output_layer.weight"] if self.config.is_value_model else []
                    self.bridge.load_hf_weights(
                        self.models, str(source_hf), allowed_mismatched_params=allowed_mismatched
                    )
            load_optimizer_master_weights(self.models, self.optimizer, self._optim_spec)
        self._checkpoint_loaded = True

    def _export_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        self._ensure_checkpoint_loaded()
        raw_iter = (
            export_fp32_master_hf_weights(self.bridge, self.models, self.optimizer, cpu=True)
            if self._reconstruct_fp32_master
            else self.bridge.export_hf_weights(self.models, cpu=True)
        )
        for name, tensor in raw_iter:
            if self.config.is_value_model and name == "lm_head.weight":
                name = "score.weight"
            yield name, tensor

    def _prepare_value_model_hf_config(self) -> None:
        self.model_config.architectures = [
            name.replace("ForCausalLM", "ForTokenClassification") for name in self.model_config.architectures
        ]
        self.model_config.num_labels = 1
        self.model_config.tie_word_embeddings = False

    def _missing_value_score_bias(self, seen_keys: set[str], dtype: torch.dtype) -> torch.Tensor | None:
        if "score.bias" in seen_keys:
            return None
        with init_empty_weights():
            value_model = self.get_transformers_auto_model_class().from_config(self.model_config)
        bias = value_model.state_dict().get("score.bias")
        shape = tuple(bias.shape) if bias is not None else None
        del value_model
        if shape is None:
            return None
        return torch.zeros(shape, dtype=dtype)

    def iter_hf_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream full HF-keyed tensors on rank 0 while draining export collectives on all ranks."""
        seen_keys: set[str] = set()
        score_dtype = torch.float32 if self._reconstruct_fp32_master else torch.bfloat16
        for name, tensor in self._export_weights():
            if self.rank == 0:
                seen_keys.add(name)
                if name == "score.weight":
                    score_dtype = tensor.dtype
                yield name, tensor
        if self.config.is_value_model and self.rank == 0:
            self._prepare_value_model_hf_config()
            bias = self._missing_value_score_bias(seen_keys, score_dtype)
            if bias is not None:
                yield "score.bias", bias

    def merge_and_save(self):
        if not self._reconstruct_fp32_master:
            self._ensure_checkpoint_loaded()
            if self.config.operation == "test":
                compare_hf_weights(self._export_weights(), self.config.test_hf_dir)
            elif self.config.operation == "merge":
                if self.config.is_value_model:
                    weights = {}
                    for name, tensor in self._export_weights():
                        if self.rank == 0:
                            weights[name] = tensor
                    if self.rank == 0:
                        self._prepare_value_model_hf_config()
                        bias = self._missing_value_score_bias(set(weights.keys()), weights["score.weight"].dtype)
                        if bias is not None:
                            weights["score.bias"] = bias
                        self.save_hf_model_and_tokenizer(weights)
                else:
                    self.bridge.save_hf_pretrained(
                        self.models, self.config.target_dir, source_path=self.config.hf_model_config_path
                    )
                if self.rank == 0:
                    validate_hf_model_output(self.config.target_dir)
                    if self.config.hf_upload:
                        self.upload_to_huggingface()
            else:
                raise ValueError(f"Unknown operation: {self.config.operation}")
            dist.barrier()
            return

        if self.config.operation == "test":
            target_dtype = self.export_dtype

            def _narrowed_collective() -> Iterator[tuple[str, torch.Tensor]]:
                for name, tensor in self._export_weights():
                    if self.rank == 0 and tensor.is_floating_point() and tensor.dtype != target_dtype:
                        tensor = tensor.to(target_dtype)
                    yield name, tensor

            atol = 1e-6 if target_dtype == torch.float32 else 1e-2
            rtol = 1e-5 if target_dtype == torch.float32 else 5e-2
            compare_hf_weights(_narrowed_collective(), self.config.test_hf_dir, atol=atol, rtol=rtol)
        elif self.config.operation == "merge":
            stream = self.iter_hf_tensors()
            if self.rank == 0:
                self.save_streamed_hf_model_and_tokenizer(stream)
                if self.config.hf_upload:
                    self.upload_to_huggingface()
            else:
                for _ in stream:
                    pass
        else:
            raise ValueError(f"Unknown operation: {self.config.operation}")
        dist.barrier()

    def cleanup(self):
        from megatron.core import parallel_state

        parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()
