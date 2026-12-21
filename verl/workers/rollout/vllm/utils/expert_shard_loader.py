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

"""Load DeepSeek-V4 expert fragments into existing unquantized vLLM storage."""

import torch

from verl.utils.expert_weight_shards import ExpertWeightFragment, copy_fragment_to_fused_expert


class VLLMExpertFragmentLoader:
    """Resolve native expert mappings and validate one complete weight-sync round.

    Only unpadded ND/transposed w13/w2 storage is supported. The loader retains
    coverage coordinates, never fragment tensors or reconstructed HF matrices.
    """

    def __init__(self, model: torch.nn.Module):
        config = model.config
        if config.model_type != "deepseek_v4":
            raise ValueError("Expert fragment loading currently requires DeepSeek-V4")
        hidden, intermediate = config.hidden_size, config.moe_intermediate_size
        params = dict(model.named_parameters())
        self._routes = {}
        self._coverage = {}
        self.layers = set()
        self._transposed = {}
        local_ids = {}
        get_mapping = getattr(model, "get_expert_mapping", None)
        if get_mapping is None:
            get_mapping = model.model.get_expert_mapping
        for param_suffix, hf_suffix, expert_id, shard_id in get_mapping():
            if shard_id not in ("w1", "w2", "w3"):
                continue
            for name, parameter in params.items():
                # vLLM mappings use a w13_/w2_ prefix; some versions
                # return the complete parameter suffix instead.
                suffix = param_suffix if param_suffix.endswith("weight") else param_suffix + "weight"
                if not name.endswith(suffix):
                    continue
                hf_name = name.replace(param_suffix, hf_suffix)
                if not hf_name.endswith((".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")):
                    continue
                owner = model.get_submodule(name.rsplit(".", 1)[0])
                if owner not in self.layers:
                    self._transposed.update(self._validate_owner(owner, hidden, intermediate))
                    self.layers.add(owner)
                key = (id(owner), expert_id)
                if key not in local_ids:
                    local_ids[key] = owner._map_global_expert_id_to_local_expert_id(expert_id)
                local_id = local_ids[key]
                parallel = owner.moe_config.moe_parallel_config
                tp_size, tp_rank = parallel.tp_size, owner.moe_config.tp_rank
                full_shape = (hidden, intermediate) if shard_id == "w2" else (intermediate, hidden)
                if intermediate % tp_size:
                    raise ValueError("Expert intermediate size must divide the actual MoE TP size")
                part = intermediate // tp_size
                origin = (0, tp_rank * part) if shard_id == "w2" else (tp_rank * part, 0)
                shape = (hidden, part) if shard_id == "w2" else (part, hidden)
                if hf_name in self._routes:
                    raise ValueError(f"Redundant expert mapping is unsupported: {hf_name}")
                self._routes[hf_name] = (parameter, local_id, tp_rank, tp_size, full_shape, origin, shape)
                if local_id != -1:
                    self._coverage[hf_name] = ([], 0)
        if not self._routes:
            raise ValueError("No compatible vLLM expert mappings were found")

    def accepts(self, name: str) -> bool:
        """Whether this model owns a route (including nonlocal EP experts) for the HF name."""
        return name in self._routes

    @staticmethod
    def _validate_owner(owner, hidden, intermediate):
        parallel = owner.moe_config.moe_parallel_config
        if getattr(owner, "quant_config", None) is not None or getattr(parallel, "enable_eplb", False):
            raise ValueError("Expert fragments do not support quantization or dynamic EPLB")
        if not owner.moe_config.is_act_and_mul or getattr(owner, "swigluoai_uninterleave", False):
            raise ValueError("Expert fragments require the standard gate/up layout")
        if intermediate % parallel.tp_size:
            raise ValueError("Expert intermediate size must divide the actual MoE TP size")
        part = intermediate // parallel.tp_size
        # Ascend 0.30 replaces both parameters after transposing, dropping custom attributes.
        # Shape alone cannot identify the orientation of square experts.
        method = type(getattr(owner, "quant_method", None))
        ascend_transpose = (
            method.__module__ == "vllm_ascend.ops.fused_moe.routed_experts"
            and method.__name__ == "AscendUnquantizedFusedMoEMethod"
        )
        transposed = {}
        for name in ("w13_weight", "w2_weight"):
            param = getattr(owner, name)
            if param.ndim != 3 or param.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise ValueError("Expert fragments require floating-point 3-D w13/w2 parameters")
            transposed[param] = getattr(param, "is_transposed", ascend_transpose)
            if param.device.type == "npu":
                if not transposed[param]:
                    raise ValueError("Initialized NPU experts require the Ascend transpose metadata")
                import torch_npu

                if torch_npu.get_npu_format(param) not in (0, 2):
                    raise ValueError("Expert fragments require ND NPU storage; NZ is unsupported")
            logical_shape = tuple(param.shape[1:])
            if transposed[param]:
                logical_shape = logical_shape[::-1]
            expected = (2 * part, hidden) if name == "w13_weight" else (hidden, part)
            if logical_shape != expected:
                raise ValueError(f"Expert fragments require unpadded {name} storage with HF-compatible axes")

        return transposed

    @torch.no_grad()
    def load(self, fragment: ExpertWeightFragment) -> None:
        """Copy one fragment, rejecting unknown names and duplicate coverage."""
        if fragment.name not in self._routes:
            raise ValueError(f"Unknown expert fragment parameter: {fragment.name}")
        param, local_id, tp_rank, tp_size, full_shape, origin, shape = self._routes[fragment.name]
        if fragment.full_shape != full_shape:
            raise ValueError(f"Expert fragment global shape mismatch: {fragment.name}")
        bounds = zip(fragment.offsets, fragment.data.shape, full_shape, strict=True)
        if fragment.data.ndim != 2 or any(start < 0 or start + size > full for start, size, full in bounds):
            raise ValueError(f"Expert fragment coordinates are out of bounds: {fragment.name}")
        if local_id == -1:
            return
        starts = tuple(max(a, b) for a, b in zip(fragment.offsets, origin, strict=True))
        ends = tuple(
            min(a + x, b + y) for a, x, b, y in zip(fragment.offsets, fragment.data.shape, origin, shape, strict=True)
        )
        if any(a >= b for a, b in zip(starts, ends, strict=True)):
            return
        rectangles, count = self._coverage[fragment.name]
        for previous_start, previous_end in rectangles:
            bounds = zip(starts, ends, previous_start, previous_end, strict=True)
            if all(max(a, c) < min(b, d) for a, b, c, d in bounds):
                raise ValueError(f"Overlapping expert fragments: {fragment.name}")
        copied = copy_fragment_to_fused_expert(
            fragment,
            param,
            local_expert_id=local_id,
            tp_rank=tp_rank,
            tp_size=tp_size,
            transposed=self._transposed[param],
        )
        rectangles.append((starts, ends))
        self._coverage[fragment.name] = (rectangles, count + copied)

    def finalize(self) -> None:
        """Require complete coverage of every local expert matrix before ACK."""
        for name, (_, count) in self._coverage.items():
            shape = self._routes[name][-1]
            if count != shape[0] * shape[1]:
                raise ValueError(f"Incomplete expert fragment update for {name}: {count}/{shape[0] * shape[1]}")
