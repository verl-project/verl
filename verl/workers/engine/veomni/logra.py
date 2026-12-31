# Copyright 2026 Individual Contributor: LoGRA contributors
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
"""LoGRA for VeOmni actors (https://arxiv.org/abs/2610.06647, Appendix B)."""

import hashlib
import math
from collections import Counter

import torch
import torch.distributed as dist
from torch import nn
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor, Shard
from torch.nn import functional as F


class _SketchLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, bias, state):
        output = F.linear(inputs, weight, bias)
        # Use the same effective dtype as the linear GEMM under autocast.
        effective_weight = weight.to(output.dtype) if ctx.needs_input_grad[0] else None
        projected = inputs.to(output.dtype).reshape(-1, inputs.shape[-1]) @ state["projection"].to(output.dtype).T
        ctx.save_for_backward(effective_weight, projected)
        ctx.state = state
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        weight, projected = ctx.saved_tensors
        derivative = grad_output.reshape(-1, grad_output.shape[-1])
        ctx.state["sketch"].add_(derivative.T @ projected)
        ctx.state["active"] = True
        grad_input = grad_output @ weight if ctx.needs_input_grad[0] else None
        grad_bias = derivative.sum(dim=0) if ctx.needs_input_grad[2] else None
        # Returning None avoids computing or materializing dL/dW, including under FSDP2.
        return grad_input, None, grad_bias, None


class LoGRALinear(nn.Linear):
    """A Linear with unchanged parameter names and a direct-sketch backward."""

    sketch_rank: int
    sketch_state: dict | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Keep inference unchanged; sketch only training backward passes."""
        if not self.training or not torch.is_grad_enabled():
            return super().forward(inputs)
        if self.sketch_state is None:
            raise RuntimeError("Construct LoGRARowAdam after model wrapping and before training")
        return _SketchLinear.apply(inputs, self.weight, self.bias, self.sketch_state)


def install_logra(model: nn.Module, rank: int, target_modules: list[str] | None = None) -> nn.Module:
    """Replace eligible native Linear modules, preserving all Parameter objects.

    Shared/frozen weights, Linear subclasses, and the language model head stay unchanged.
    A rank must be smaller than both matrix dimensions to be selected. Names in
    target_modules match complete names or dotted suffixes.
    """
    if rank < 1:
        raise ValueError("LoGRA rank must be positive")
    aliases = Counter(p for _, p in model.named_parameters(remove_duplicate=False))

    selected = []
    unmatched = set(target_modules or [])
    for name, module in model.named_modules():
        if isinstance(module, LoGRALinear):
            raise ValueError("LoGRA is already installed")
        if type(module) is not nn.Linear or not module.weight.requires_grad:
            continue
        if aliases[module.weight] != 1 or rank >= min(module.weight.shape):
            continue
        parts = name.split(".")
        if parts[-1] == "lm_head" or "visual" in parts:
            continue
        if target_modules is not None:
            matches = {key for key in target_modules if name == key or name.endswith("." + key)}
            if not matches:
                continue
            unmatched.difference_update(matches)
        if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks:
            raise ValueError(f"LoGRA does not replace Linear modules with existing hooks: {name}")
        selected.append((name, module))
    if unmatched:
        raise ValueError(f"No eligible LoGRA weights for target_modules: {sorted(unmatched)}")
    if not selected:
        raise ValueError("No eligible Linear weights for LoGRA; check rank and module selection")
    for name, module in selected:
        replacement = LoGRALinear(module.in_features, module.out_features, module.bias is not None, device="meta")
        replacement.weight = module.weight
        replacement.bias = module.bias
        replacement.train(module.training)
        replacement.sketch_rank = rank
        if name:
            model.set_submodule(name, replacement)
        else:
            model = replacement
    return model


def parameter_coverage(model: nn.Module) -> list[dict]:
    """Report every unique parameter's shape, dtype, size, and update policy."""
    targets = {m.weight for m in model.modules() if isinstance(m, LoGRALinear)}
    rows = []
    for name, param in model.named_parameters():
        update = "logra_rowadam" if param in targets else "adamw"
        rows.append(
            {
                "name": name,
                "shape": list(param.shape),
                "numel": param.numel(),
                "dtype": str(param.dtype),
                "update": update if param.requires_grad else "frozen",
            }
        )
    return rows


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class LoGRARowAdam(torch.optim.AdamW):
    """RowAdam on direct sketches, native AdamW on all remaining trainable weights.

    Sketches and projections are replicated; FSDP2 weights must use one-dimensional
    Shard(0). The process group averages sketches once per update. Weight updates
    use in-place matrix multiplication on local rows, with decoupled weight decay. Unlike
    the reference training recipe, no token renormalization or KL controller is used.
    """

    row_beta2 = 0.95
    row_eps = 1e-8

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
        seed: int = 0,
        process_group: dist.ProcessGroup | None = None,
        fused: bool = False,
    ):
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        super().__init__(trainable.values(), lr=lr, betas=betas, weight_decay=weight_decay, fused=fused)
        self.param_names = tuple(trainable)
        self.seed = seed
        self.process_group = process_group
        self.world_size = dist.get_world_size(process_group) if process_group is not None else 1
        self.rank = dist.get_rank(process_group) if process_group is not None else 0
        self.layers = [(name, m, m.weight) for name, m in model.named_modules() if isinstance(m, LoGRALinear)]
        if not self.layers:
            raise ValueError("Install LoGRA Linear modules before constructing RowAdam")
        self._row_offsets = {p: self._row_offset(p) for _, _, p in self.layers}
        self._grads_finite = None
        # Let AdamW own step dispatch. Calling a wrapped AdamW.step() from a step
        # override can run VeOmni's optimizer hooks twice.
        self.register_step_pre_hook(self._prepare_step)
        self.register_step_post_hook(self._step_rows)
        for name, module, parameter in self.layers:
            if parameter.dtype not in (torch.float32, torch.float64):
                raise ValueError("LoGRA requires FP32 parameter storage (FP64 is supported for reference tests)")
            local = _local(parameter)
            state = self.state[parameter]
            state.update(
                step=torch.tensor(0, dtype=torch.int64, device="cpu"),
                active=False,
                projection=local.new_empty((module.sketch_rank, module.in_features)),
                sketch=local.new_zeros((module.out_features, module.sketch_rank)),
                row_second_moment=local.new_zeros(module.out_features),
            )
            self._refresh_projection(name, state)
            module.sketch_state = state

    def _refresh_projection(self, name: str, state: dict) -> None:
        # Use a private RNG so every rank gets the same projection without changing dropout.
        name_seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
        projection = state["projection"]
        generator = torch.Generator(device=projection.device)
        generator.manual_seed((self.seed + name_seed + state["step"].item()) % (2**63))
        projection.bernoulli_(0.5, generator=generator).mul_(2).sub_(1).div_(math.sqrt(projection.size(0)))

    def _row_offset(self, parameter: torch.Tensor) -> int:
        if not isinstance(parameter, DTensor):
            if self.world_size != 1:
                raise ValueError("Distributed LoGRA requires FSDP2-sharded target parameters")
            return 0
        mesh = parameter.device_mesh
        if mesh.ndim != 1 or parameter.placements != (Shard(0),):
            raise ValueError("LoGRA currently requires a one-dimensional FSDP2 Shard(0) mesh")
        if mesh.size() != self.world_size or mesh.get_local_rank() != self.rank:
            raise ValueError("LoGRA process group must match the FSDP2 parameter mesh")
        rows = parameter.size(0)
        return min(self.rank * math.ceil(rows / self.world_size), rows)

    @torch.no_grad()
    def zero_grad(self, set_to_none=True):
        """Clear dense gradients and sketches without refreshing the projection."""
        super().zero_grad(set_to_none=set_to_none)
        for _, _, parameter in self.layers:
            state = self.state[parameter]
            if state["active"]:
                state["sketch"].zero_()
                state["active"] = False
        self._grads_finite = None

    def _synchronize(self) -> list[dict]:
        # Synchronize usage before issuing per-layer collectives, including on ranks
        # where a layer was unused. A bypassed Linear must fail on every rank.
        flags = [2 if p.grad is not None else int(self.state[p]["active"]) for _, _, p in self.layers]
        if self.world_size > 1:
            usage = torch.tensor(flags, device=self.layers[0][2].device)
            dist.all_reduce(usage, op=dist.ReduceOp.MAX, group=self.process_group)
            flags = usage.tolist()
        if 2 in flags:
            raise RuntimeError(f"LoGRA target {self.layers[flags.index(2)][0]} received a dense weight gradient")
        active = [self.state[p] for (_, _, p), used in zip(self.layers, flags, strict=True) if used]
        if self.world_size > 1:
            for state in active:
                state["active"] = True
                dist.all_reduce(state["sketch"], group=self.process_group)
                state["sketch"].div_(self.world_size)
        return active

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Clip the joint L2 norm of reconstructed sketch gradients and dense gradients.

        Computes ||S A||_F using small Gram matrices, without constructing a dense
        gradient. Replicated sketches are counted once; dense shard squares are summed.
        A non-finite norm causes the entire subsequent optimizer step to be skipped.
        """
        if max_norm < 0:
            raise ValueError("max_norm must be nonnegative")
        if self._grads_finite is not None:
            raise RuntimeError("LoGRA gradients have already been clipped for this step")
        sketches = self._synchronize()
        dense_grads = [_local(p.grad) for p in self.param_groups[0]["params"] if p.grad is not None]
        square = _local(self.layers[0][2]).new_zeros(())
        for grad in dense_grads:
            square.add_(torch.linalg.vector_norm(grad, dtype=square.dtype).square())
        if self.world_size > 1:
            dist.all_reduce(square, group=self.process_group)
        for state in sketches:
            s, a = state["sketch"], state["projection"]
            square = square + ((s.T @ s) * (a @ a.T)).sum().clamp_min(0)
        norm = square.sqrt()
        self._grads_finite = bool(torch.isfinite(norm))
        if self._grads_finite and max_norm != math.inf:
            coefficient = (max_norm / (norm + 1e-6)).clamp(max=1.0)
            for grad in dense_grads:
                grad.mul_(coefficient)
            for state in sketches:
                state["sketch"].mul_(coefficient)
        return norm

    def _prepare_step(self, optimizer, args, kwargs):
        """Check both sets of gradients before AdamW can update any dense parameters."""
        if kwargs.get("closure") is not None or (len(args) > 1 and args[1] is not None):
            raise ValueError("LoGRA does not support optimizer closures")
        if self._grads_finite is None:
            self.clip_grad_norm_(float("inf"))
        if not self._grads_finite:
            self.zero_grad()

    @torch.no_grad()
    def _step_rows(self, optimizer, args, kwargs):
        """Update the sharded rows skipped by AdamW because their .grad is None."""
        group = self.param_groups[0]
        for name, _, parameter in self.layers:
            state = self.state[parameter]
            if not state["active"]:
                continue
            sketch = state["sketch"]
            state["step"].add_(1)
            moment = state["row_second_moment"]
            moment.lerp_(sketch.square().mean(dim=1), 1 - self.row_beta2)
            rms = (moment / (1 - self.row_beta2 ** state["step"].item())).sqrt()
            tiny = torch.finfo(sketch.dtype).tiny
            epsilon = (self.row_eps * rms.mean()).clamp_min(tiny)
            update = sketch / (rms[:, None] + epsilon)
            update.mul_(sketch.norm() / update.norm().clamp_min(tiny))
            weight = _local(parameter)
            # Apply decay and the projected update directly to this rank's rows.
            local_update = update.narrow(0, self._row_offsets[parameter], weight.size(0))
            decay = 1 - group["lr"] * group["weight_decay"]
            weight.addmm_(local_update, state["projection"], beta=decay, alpha=-group["lr"])
            self._refresh_projection(name, state)
            state["sketch"].zero_()
            state["active"] = False
        self._grads_finite = None

    def _signature(self):
        return {
            "version": 1,
            "param_names": self.param_names,
            "world_size": self.world_size,
            "rank": self.rank,
            "seed": self.seed,
            "beta2": self.row_beta2,
            "eps": self.row_eps,
            "layers": [(name, tuple(p.shape), module.sketch_rank) for name, module, p in self.layers],
        }

    def state_dict(self):
        """Save optimizer state and the same-topology, step-boundary restore contract."""
        if any(self.state[p]["active"] for _, _, p in self.layers):
            raise RuntimeError("Save LoGRA checkpoints at an optimizer step boundary")
        result = super().state_dict()
        # The scratch buffer is empty at a step boundary. Keep it out of the
        # checkpoint without mutating the live optimizer's state dictionaries.
        for key, state in result["state"].items():
            if "sketch" in state:
                result["state"][key] = {k: v for k, v in state.items() if k not in ("sketch", "active")}
        result["logra"] = self._signature()
        return result

    def load_state_dict(self, state_dict):
        """Restore and rebind each Linear to its loaded projection and optimizer state."""
        if state_dict.get("logra") != self._signature():
            raise ValueError("LoGRA checkpoint configuration or topology does not match")
        # Validate before AdamW replaces the state referenced by the Linear modules.
        saved_ids = state_dict["param_groups"][0]["params"]
        indices = dict(zip(self.param_groups[0]["params"], saved_ids, strict=True))
        for _, _, param in self.layers:
            saved = state_dict["state"][indices[param]]
            for key in ("projection", "row_second_moment"):
                if saved[key].shape != self.state[param][key].shape or not torch.isfinite(saved[key]).all():
                    raise ValueError(f"Invalid LoGRA checkpoint tensor: {key}")
            if (saved["row_second_moment"] < 0).any():
                raise ValueError("LoGRA checkpoint contains a negative second moment")
            if saved["step"].item() < 0:
                raise ValueError("LoGRA checkpoint is not at a valid optimizer step boundary")

        super().load_state_dict(state_dict)
        for _, module, param in self.layers:
            state = self.state[param]
            # Fused AdamW loads step counters onto the device. RowAdam uses a host counter for its RNG.
            state["step"] = state["step"].to(device="cpu", dtype=torch.int64)
            state["sketch"] = module.sketch_state["sketch"].zero_()
            state["active"] = False
            module.sketch_state = state
        self._grads_finite = None
