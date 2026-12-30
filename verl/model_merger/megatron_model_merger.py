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

import re
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import init_empty_weights

from verl.workers.engine.megatron.models.bridge_checkpoint import (
    _UNSET,
    build_conversion_model,
    build_conversion_optimizer,
    compare_hf_weights,
    export_fp32_master_hf_weights,
    get_bridge_conversion_tasks,
    get_dynamic_pipeline_shards,  # noqa: F401 (compatibility for existing callers)
    initialize_conversion,
    inspect_optimizer_dist_checkpoint,
    load_conversion_checkpoint,
    load_optimizer_master_weights,
    resolve_optimizer_conversion_parallelism,
)

from .base_model_merger import BaseModelMerger, ModelMergerConfig
from .fsdp_model_merger import _map_internal_keys_to_hf
from .output_validation import validate_hf_model_output


def _describe_conversion_task(task) -> tuple[str, tuple[str, ...]]:
    raw_name = str(getattr(task, "global_param_name", None) or getattr(task, "param_name", None) or "<unknown>")
    mapping = getattr(task, "mapping", None)
    hf_param = getattr(mapping, "hf_param", None)
    if isinstance(hf_param, str):
        hf_names = (hf_param,)
    elif isinstance(hf_param, dict):
        hf_names = tuple(str(v) for v in hf_param.values())
    else:
        hf_names = ()
    return raw_name, hf_names


def _is_mutable_moe_correction_buffer(task) -> bool:
    raw_name, hf_names = _describe_conversion_task(task)
    return any("e_score_correction_bias" in cand or "expert_bias" in cand for cand in (raw_name, *hf_names))


_SHARDED_SAFETENSORS_RE = re.compile(r"^model-\d+-of-\d+\.safetensors$")
_SHARDED_BIN_RE = re.compile(r"^pytorch_model-\d+-of-\d+\.bin$")


def _has_hf_weight_files(directory: Path) -> bool:
    """Return True only when ``directory`` contains Bridge-readable safetensors weights."""
    if not directory.is_dir():
        return False
    if (directory / "model.safetensors").is_file() or (directory / "model.safetensors.index.json").is_file():
        return True
    return any(entry.is_file() and _SHARDED_SAFETENSORS_RE.match(entry.name) for entry in directory.iterdir())


def _has_legacy_bin_weight_files(directory: Path) -> bool:
    """Return True when ``directory`` contains legacy PyTorch ``.bin`` checkpoint files."""
    if not directory.is_dir():
        return False
    if (directory / "pytorch_model.bin").is_file() or (directory / "pytorch_model.bin.index.json").is_file():
        return True
    return any(entry.is_file() and _SHARDED_BIN_RE.match(entry.name) for entry in directory.iterdir())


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
        from verl.workers.engine.megatron.models.bridge import AutoBridge

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        if config.tie_word_embedding and not config.is_value_model:
            self.model_config.tie_word_embeddings = True
            if getattr(self.model_config, "text_config", None) is not None:
                self.model_config.text_config.tie_word_embeddings = True
        hf_config = deepcopy(self.model_config)
        if config.is_value_model:
            # Bridge builds the backbone as a causal LM; the engine's standard
            # pre-wrap hook replaces its output layer with a scalar value head.
            hf_config.architectures = [
                name.replace("ForTokenClassification", "ForCausalLM") for name in hf_config.architectures
            ]
            hf_config.tie_word_embeddings = False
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
                grad_reduce_in_fp32=self._optim_spec.grad_reduce_in_fp32,
                first_stage_layers=parallel_cfg["first_stage_layers"],
                last_stage_layers=parallel_cfg["last_stage_layers"],
                pipeline_model_parallel_layout=parallel_cfg.get("pipeline_model_parallel_layout"),
                account_for_embedding_in_pipeline_split=parallel_cfg.get(
                    "account_for_embedding_in_pipeline_split", False
                ),
                account_for_loss_in_pipeline_split=parallel_cfg.get("account_for_loss_in_pipeline_split", False),
                mtp_num_layers=parallel_cfg.get("mtp_num_layers", _UNSET),
                moe_router_dtype=parallel_cfg.get("moe_router_dtype", _UNSET),
                preserve_pipeline_layout=parallel_cfg.get("preserve_pipeline_layout", False),
                frozen_param_names=self._optim_spec.frozen_param_names,
                saved_model_space_param_keys=self._optim_spec.saved_model_space_param_keys,
            )
            self.optimizer = build_conversion_optimizer(
                self.models,
                use_distributed_optimizer=self._optim_spec.use_distributed_optimizer,
                bf16=parallel_cfg["bf16"],
                fp16=parallel_cfg["fp16"],
                overlap_param_gather_with_optimizer_step=self._optim_spec.overlap_param_gather_with_optimizer_step,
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
            tasks = get_bridge_conversion_tasks(self.bridge, self.models)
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

    def _validate_unpopulated_conversion_tasks(
        self,
        populated_params: set[torch.nn.Parameter],
        *,
        source_hf: Path | None,
        base_hf: Path | None,
        bin_only_hf: Path | None = None,
    ) -> bool:
        populated_ids = {id(p) for p in populated_params}
        tasks = get_bridge_conversion_tasks(self.bridge, self.models) or ()

        local_needs_fallback = False
        local_error: tuple[str, str] | None = None
        for task in tasks:
            if task is None or getattr(task, "param_weight", None) is None:
                continue
            pw = task.param_weight
            if id(pw) in populated_ids:
                continue
            local_needs_fallback = True
            raw_name, hf_names = _describe_conversion_task(task)
            label = f"{raw_name} ({', '.join(hf_names)})" if hf_names else raw_name
            if source_hf is None:
                if bin_only_hf is not None:
                    local_error = (
                        "ValueError",
                        f"Conversion task {label!r} is not stored in optimizer/dist_ckpt and {bin_only_hf} only "
                        "provides legacy PyTorch .bin weights, which Megatron-Bridge SafeTensorsStateSource cannot "
                        "load. Provide safetensors weights or include model/dist_ckpt in the checkpoint.",
                    )
                else:
                    local_error = (
                        "FileNotFoundError",
                        f"Conversion task {label!r} is not stored in optimizer/dist_ckpt and neither model/dist_ckpt, "
                        "model/huggingface, nor --base_model_path provides safetensors weights; refusing to export "
                        "uninitialized parameters or buffers.",
                    )
                break
            if base_hf is not None and source_hf == base_hf:
                if getattr(pw, "requires_grad", False) or _is_mutable_moe_correction_buffer(task):
                    local_error = (
                        "ValueError",
                        f"Conversion task {label!r} is trained or mutated outside optimizer/dist_ckpt, so falling "
                        f"back to --base_model_path ({base_hf}) would export stale step-0 weights. Include "
                        "model/dist_ckpt or model/huggingface in the checkpoint.",
                    )
                    break

        world_needs_fallback = local_needs_fallback
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            gathered: list[tuple[bool, tuple[str, str] | None]] = [(False, None)] * dist.get_world_size()
            dist.all_gather_object(gathered, (local_needs_fallback, local_error))
            local_error = next((err for _, err in gathered if err is not None), None)
            world_needs_fallback = any(need for need, _ in gathered)

        if local_error is not None:
            exc_kind, msg = local_error
            if exc_kind == "FileNotFoundError":
                raise FileNotFoundError(msg)
            raise ValueError(msg)
        return world_needs_fallback

    def _ensure_checkpoint_loaded(self) -> None:
        if self._checkpoint_loaded:
            return
        local_dir = Path(self.config.local_dir)
        model_dist_ckpt = local_dir / "model" / "dist_ckpt"
        if not self._reconstruct_fp32_master:
            load_conversion_checkpoint(self.models, model_dist_ckpt)
        else:
            assert self._optim_spec is not None and self.optimizer is not None
            has_model_dist_ckpt = (model_dist_ckpt / ".metadata").is_file()
            if has_model_dist_ckpt:
                load_conversion_checkpoint(self.models, model_dist_ckpt)
                load_optimizer_master_weights(self.models, self.optimizer, self._optim_spec)
            else:
                populated_params = load_optimizer_master_weights(self.models, self.optimizer, self._optim_spec)
                hf_ckpt = local_dir / "model" / "huggingface"
                base_hf = Path(self.config.base_model_path) if self.config.base_model_path else None
                source_hf = (
                    hf_ckpt
                    if _has_hf_weight_files(hf_ckpt)
                    else (base_hf if base_hf is not None and _has_hf_weight_files(base_hf) else None)
                )
                bin_only_hf: Path | None = None
                if source_hf is None:
                    if _has_legacy_bin_weight_files(hf_ckpt):
                        bin_only_hf = hf_ckpt
                    elif base_hf is not None and _has_legacy_bin_weight_files(base_hf):
                        bin_only_hf = base_hf
                needs_hf_fallback = self._validate_unpopulated_conversion_tasks(
                    populated_params or set(),
                    source_hf=source_hf,
                    base_hf=base_hf,
                    bin_only_hf=bin_only_hf,
                )
                if needs_hf_fallback and source_hf is not None:
                    allowed_mismatched = ["output_layer.weight"] if self.config.is_value_model else []
                    self.bridge.load_hf_weights(
                        self.models, str(source_hf), allowed_mismatched_params=allowed_mismatched
                    )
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

    def _build_rank0_meta_and_key_sets(self):
        if self.rank != 0:
            return None, set(), set()
        if self.config.is_value_model:
            self._prepare_value_model_hf_config()
        auto_model_class = self.get_transformers_auto_model_class()
        with init_empty_weights():
            meta_model = auto_model_class.from_config(
                deepcopy(self.model_config),
                torch_dtype=self.export_dtype,
                trust_remote_code=self.config.trust_remote_code,
            )

        preserved_names = {name for name, _ in meta_model.named_buffers()}
        preserved_names.update(name for name, p in meta_model.named_parameters() if p.dtype != self.export_dtype)
        get_dtype_plan = getattr(meta_model, "_get_dtype_plan", None)
        if callable(get_dtype_plan):
            dtype_plan = get_dtype_plan(self.export_dtype) or {}
            keep_patterns = [pat for pat, dt in dtype_plan.items() if dt != self.export_dtype]
            if keep_patterns:
                try:
                    from transformers.core_model_loading import build_glob_alternation

                    keep_re, _, _ = build_glob_alternation(keep_patterns)
                    preserved_names.update(name for name, _ in meta_model.named_parameters() if keep_re.search(name))
                except ImportError:
                    preserved_names.update(
                        name for name, _ in meta_model.named_parameters() if any(pat in name for pat in keep_patterns)
                    )
        get_ignored_modules = getattr(meta_model, "get_ignore_modules_in_mixed_precision", None)
        ignored_classes = get_ignored_modules() if callable(get_ignored_modules) else None
        if ignored_classes:
            for module_name, module in meta_model.named_modules():
                if isinstance(module, ignored_classes):
                    prefix = f"{module_name}." if module_name else ""
                    preserved_names.update(f"{prefix}{name}" for name, _ in module.named_parameters())

        tied_aliases: set[str] = set()
        tie_word_embeddings = getattr(self.model_config, "tie_word_embeddings", False) or getattr(
            getattr(self.model_config, "text_config", None), "tie_word_embeddings", False
        )
        if tie_word_embeddings and not self.config.is_value_model:
            meta_model.tie_weights()
            canonical_by_id: dict[int, str] = {}
            for name, param in meta_model.named_parameters(remove_duplicate=False):
                pid = id(param)
                if pid not in canonical_by_id:
                    canonical_by_id[pid] = name
                else:
                    tied_aliases.add(name)

        tied_aliases = _map_internal_keys_to_hf(meta_model, tied_aliases)
        preserved_names = _map_internal_keys_to_hf(meta_model, preserved_names)
        return meta_model, tied_aliases, preserved_names

    def iter_hf_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream full HF-keyed tensors on rank 0 while draining export collectives on all ranks."""
        _, tied_aliases, _ = self._build_rank0_meta_and_key_sets()
        seen_keys: set[str] = set()
        score_dtype = torch.float32 if self._reconstruct_fp32_master else torch.bfloat16
        for name, tensor in self._export_weights():
            if self.rank == 0:
                if name in tied_aliases:
                    continue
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
                compare_hf_weights(
                    self.iter_hf_tensors() if self.config.is_value_model else self._export_weights(),
                    self.config.test_hf_dir,
                )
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
            _, tied_aliases, preserved_names = self._build_rank0_meta_and_key_sets()

            def _narrowed_collective() -> Iterator[tuple[str, torch.Tensor]]:
                seen_keys: set[str] = set()
                score_dtype = target_dtype
                for name, tensor in self._export_weights():
                    if self.rank == 0:
                        if name in tied_aliases:
                            continue
                        seen_keys.add(name)
                        if tensor.is_floating_point() and tensor.dtype != target_dtype and name not in preserved_names:
                            tensor = tensor.to(target_dtype)
                        if name == "score.weight":
                            score_dtype = tensor.dtype
                        yield name, tensor
                if self.config.is_value_model and self.rank == 0:
                    self._prepare_value_model_hf_config()
                    bias = self._missing_value_score_bias(seen_keys, score_dtype)
                    if bias is not None:
                        if (
                            bias.is_floating_point()
                            and bias.dtype != target_dtype
                            and "score.bias" not in preserved_names
                        ):
                            bias = bias.to(target_dtype)
                        yield "score.bias", bias

            atol = 1e-6 if target_dtype == torch.float32 else 1e-2
            rtol = 1e-5 if target_dtype == torch.float32 else 5e-2
            compare_hf_weights(_narrowed_collective(), self.config.test_hf_dir, atol=atol, rtol=rtol)
        elif self.config.operation == "merge":
            meta_model, tied_aliases, preserved_names = self._build_rank0_meta_and_key_sets()
            stream = self.iter_hf_tensors()
            if self.rank == 0:
                self.save_streamed_hf_model_and_tokenizer(
                    stream,
                    model=meta_model,
                    tied_aliases=tied_aliases,
                    preserved_names=preserved_names,
                )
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
