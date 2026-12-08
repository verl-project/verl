# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Host-swapped AdamW for the "parameters stay on the device" DSV4.1 layout.

The default FSDP-Turbo plan offloads parameters and gradients to host memory
(``fsdp_plan.cpu_offload`` is wired from ``fsdp_config.offload_policy``), which
keeps one host copy of each for the whole run. The alternative layout keeps
parameters and gradients on device and asks the optimizer to keep its moments
on the host, swapping them back in batches inside ``step()``:

    actor_rollout_ref.actor.fsdp_config.offload_policy=False
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.optim.optimizer_impl=verl.workers.engine.fsdp.utils.dsv41_swap_optim
    actor_rollout_ref.actor.optim.optimizer=AdamWSwapSafe

``fsdp_turbo.memory.swap_optimizer.AdamWSwap`` already implements the swap, but
it cannot be checkpointed: its device ``state`` entries are zero-storage
placeholders while the authoritative moments live in
``param_to_cpu_states_map``, keyed by live parameter objects. A plain
``Optimizer.state_dict()`` would save empty tensors and no checkpoint could be
mapped back onto those objects, so :class:`AdamWSwapSafe` refuses both
``state_dict()`` and ``load_state_dict()`` instead of saving or restoring
garbage. Keep ``trainer.save_freq=-1`` and do not resume from a checkpoint.

``AdamWSwap`` also assumes every parameter it is given is an FSDP-managed
DTensor: it allocates a device moment per parameter and immediately calls
``.to_local()``. ``FSDPEngine._build_optimizer`` passes ``module.parameters()``,
which also contains plain tensors -- frozen replicated submodules excluded from
the FSDP plan (e.g. the vision tower) and the host-offload Engram tables
(``_engram_host_offload``, CPU parameters whose sparse gradients are applied
outside this optimizer). :func:`split_swap_params` drops them before
construction; a trainable plain parameter that is neither frozen nor an Engram
table is rejected rather than silently left unoptimized.

``mem_fraction_static`` and ``param_prefetch`` are the ``AdamWSwap`` knobs; set
them through ``actor_rollout_ref.actor.optim.override_optimizer_config``. Unset
knobs keep ``AdamWSwap``'s own defaults.
"""

from __future__ import annotations

import logging
import os

from fsdp_turbo.memory.swap_optimizer import AdamWSwap

logger = logging.getLogger(__name__)
# Worker-side modules default to the Ray worker's root level (WARNING), which
# would swallow the informational swap markers below. Follow verl's other
# worker modules and honour VERL_LOGGING_LEVEL.
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def validate_mem_fraction(value: float, source: str) -> float:
    """Reject a fraction outside (0, 1]: 0 would make the swap batch unusable."""
    value = float(value)
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{source} must be in (0, 1], got {value}")
    return value


def split_swap_params(params):
    """Split ``module.parameters()`` into FSDP-managed params and the rest.

    Only FSDP-managed, trainable parameters have device DTensor moments to
    swap. Frozen replicated parameters and the host-offload Engram tables are
    plain tensors that ``AdamWSwap`` cannot handle: it would call ``.to_local()``
    on them, and for an Engram table it would first allocate a full table-sized
    moment on the device.

    Args:
        params: Iterable of ``torch.nn.Parameter`` (``module.parameters()``).

    Returns:
        ``(managed, skipped)`` -- two lists in input order.

    Raises:
        ValueError: a trainable plain parameter that is neither frozen nor
            marked ``_engram_host_offload``; silently dropping it would stop
            training part of the model.
    """
    managed, skipped = [], []
    for param in params:
        is_sharded = hasattr(param, "to_local")
        trainable = bool(getattr(param, "requires_grad", False))
        if getattr(param, "_engram_host_offload", False):
            # Host Engram table: its sparse rows are updated outside this
            # optimizer, so it is never swappable -- trainable or not.
            skipped.append(param)
        elif is_sharded and trainable:
            managed.append(param)
        elif is_sharded or not trainable:
            # Frozen FSDP param or frozen plain param.
            skipped.append(param)
        else:
            shape = tuple(getattr(param, "shape", ()))
            raise ValueError(
                "AdamWSwapSafe received a trainable parameter that is neither FSDP-managed nor a "
                f"host-offload Engram table: {type(param).__name__} shape={shape}. The host-swap "
                "optimizer can only update DTensor parameters; pass a filtered parameter list."
            )
    return managed, skipped


_NO_OPTIMIZER_CHECKPOINT = (
    "AdamWSwapSafe keeps the authoritative Adam moments in param_to_cpu_states_map keyed by "
    "live parameter objects, so optimizer checkpoints cannot be saved or restored; keep "
    "trainer.save_freq=-1 and do not resume from a checkpoint."
)


class AdamWSwapSafe(AdamWSwap):
    """``AdamWSwap`` that refuses optimizer checkpoints instead of saving garbage.

    The host moments are keyed by the live parameter objects, so a saved state
    cannot be mapped back onto them without the FSDP2 sharded-state plumbing
    that this branch does not have. Both ``state_dict`` and ``load_state_dict``
    raise; keep ``trainer.save_freq=-1`` and do not resume from a checkpoint.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-2,
        amsgrad=False,
        *,
        maximize=False,
        mem_fraction_static=None,
        param_prefetch=False,
        **kwargs,
    ):
        managed, skipped = split_swap_params(list(params))
        if not managed:
            raise ValueError(
                "AdamWSwapSafe found no FSDP-managed trainable parameters; the actor must run with "
                "a sharded engine and at least one trainable sharded parameter."
            )

        swap_kwargs = {}
        if mem_fraction_static is not None:
            swap_kwargs["mem_fraction_static"] = validate_mem_fraction(mem_fraction_static, "mem_fraction_static")
        super().__init__(
            managed,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            maximize=maximize,
            param_prefetch=bool(param_prefetch),
            **swap_kwargs,
            **kwargs,
        )

        self._swap_skipped_plain = len(skipped)
        self._swap_first_step_logged = False
        logger.info(
            "[dsv41-swap] AdamWSwapSafe: params=%d skipped_plain=%d mem_fraction_static=%.2f "
            "param_prefetch=%s",
            len(self.param_to_cpu_states_map),
            len(skipped),
            float(self.mem_fraction_static),
            bool(param_prefetch),
        )

    def state_dict(self):
        raise RuntimeError(_NO_OPTIMIZER_CHECKPOINT)

    def load_state_dict(self, *args, **kwargs):
        raise RuntimeError(_NO_OPTIMIZER_CHECKPOINT)

    def step(self, closure=None):
        loss = super().step(closure)
        if not self._swap_first_step_logged:
            self._swap_first_step_logged = True
            swap_numel = int(self.swap_numel)
            batch_bytes = swap_numel * self.byte_param * (len(self.swap_state_keys) + 1)
            logger.info(
                "[dsv41-swap] first optimizer step: swap_numel=%d (%.3f GiB of moments+param "
                "buffer per device batch)",
                swap_numel,
                batch_bytes / 1024**3,
            )
        return loss
