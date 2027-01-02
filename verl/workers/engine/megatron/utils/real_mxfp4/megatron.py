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

"""Run Megatron-Core's routed experts (``TEGroupedMLP``) as W4A4 MXFP4 MLPs."""

from typing import Iterable

import torch
import torch.nn.functional as F
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP

from .config import BACKWARD_MODES
from .grouped_mlp import mxfp4_grouped_mlp

# verl's MXFP4 operands are not padded along the contraction, which Primus-Turbo's MXFP4 GEMMs run in steps of 128.
_DIM_ALIGNMENT = 128


class MXFP4GroupedMLP(TEGroupedMLP):
    """``TEGroupedMLP`` whose forward is :func:`mxfp4_grouped_mlp`.

    The parameters, checkpointing and expert parallelism are the parent's; only the expert computation changes.
    The router probabilities scale the down projection's output instead of its input, as at inference, so the
    MLP needs none of the parent's activation recompute or quantization padding.
    """

    real_mxfp4_backward: str

    def forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
        output_buffer: torch.Tensor | None = None,
        grad_input_buffer: torch.Tensor | None = None,
    ):
        if output_buffer is not None or grad_input_buffer is not None:
            raise NotImplementedError("MXFP4 routed experts do not write into preallocated NCCL-EP buffers")
        x = permuted_local_hidden_states
        group_lens = tokens_per_expert.to(device=x.device, dtype=torch.int64)
        group_offs = F.pad(group_lens.cumsum(0), (1, 0))
        output = mxfp4_grouped_mlp(
            x,
            permuted_probs,
            group_lens,
            group_offs,
            _expert_weights(self.linear_fc1),
            _expert_weights(self.linear_fc2),
            self.real_mxfp4_backward,
        )
        return output, None


def _expert_weights(linear: torch.nn.Module) -> list[torch.Tensor]:
    return [getattr(linear, f"weight{i}") for i in range(linear.num_gemms)]


def _check_expert_mlp(name: str, module: TEGroupedMLP) -> None:
    config = module.config
    problems = []
    if not (config.gated_linear_unit and config.activation_func is F.silu):
        problems.append("the experts' activation is not SwiGLU")
    if config.moe_mlp_glu_interleave_size is not None or config.activation_func_clamp_value is not None:
        problems.append("interleaved or clamped GLU")
    if getattr(config, "glu_linear_offset", 0.0):
        problems.append("glu_linear_offset")
    if config.moe_apply_probs_on_input:
        problems.append("moe_apply_probs_on_input")
    if getattr(module, "_with_fused_impl", False):
        problems.append("the Transformer Engine op fuser")
    for linear in (module.linear_fc1, module.linear_fc2):
        if linear.use_bias:
            problems.append("expert biases")
        if not all(hasattr(linear, f"weight{i}") for i in range(linear.num_gemms)):
            problems.append("a single grouped weight")
        elif linear.weight0.shape[-1] % _DIM_ALIGNMENT:
            problems.append(f"a hidden or FFN size that is not a multiple of {_DIM_ALIGNMENT}")
    if module.tp_group.size() != 1:
        problems.append(f"expert tensor parallelism ({module.tp_group.size()})")
    if problems:
        raise ValueError(f"MXFP4 training cannot run {name}: {', '.join(sorted(set(problems)))}")


def convert_routed_experts(models: Iterable[torch.nn.Module], backward: str) -> int:
    """Switch every routed-expert ``TEGroupedMLP`` of the (unwrapped) model chunks to MXFP4; returns how many."""
    if backward not in BACKWARD_MODES:
        raise ValueError(f"MXFP4 backward must be one of {BACKWARD_MODES}, got {backward!r}")
    converted = 0
    for model in models:
        for name, module in model.named_modules():
            if isinstance(module, SequentialMLP):
                raise ValueError(f"MXFP4 training runs grouped-GEMM experts (moe_grouped_gemm=True), got {name}")
            if type(module) is not TEGroupedMLP:
                continue
            _check_expert_mlp(name, module)
            module.__class__ = MXFP4GroupedMLP
            module.real_mxfp4_backward = backward
            converted += 1
    if converted == 0:
        raise ValueError("MXFP4 training found no routed experts to train")
    return converted
