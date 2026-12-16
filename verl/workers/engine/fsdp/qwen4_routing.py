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

"""Qwen4 gate replay for packed FSDP-Turbo actors with CP=SP=1."""

from functools import partial

import torch


class Qwen4Routing:
    """Bind each gate to its decoder slot, independent of forward or recompute order."""

    def __init__(self, model):
        layers = model.model.language_model.layers
        gates = [layer.mlp.gate for layer in layers]
        if not gates or len(set(gates)) != len(gates):
            raise ValueError("Qwen4 R3 requires a distinct gate per decoder layer")
        self.layer_count = len(gates)
        self.top_k = model.config.text_config.num_experts_per_tok
        if self.top_k < 2:
            raise ValueError("Qwen4 R3 requires top_k >= 2 to recognize zero-filled rows")
        self.clear()
        for index, gate in enumerate(gates):
            gate.register_forward_hook(partial(self._select, index))

    def clear(self):
        self._routes = None
        self._seen = set()

    def prepare(self, micro_batch, pad_size):
        """Keep the current packed routes alive through the matching backward."""
        self.clear()
        routes = micro_batch.get("routed_experts")
        if routes is None:
            raise RuntimeError("Missing rollout routes. Enable rollout.enable_rollout_routing_replay.")
        ids = micro_batch["input_ids"]
        if routes.is_nested:
            if not torch.equal(routes.offsets(), ids.offsets()):
                raise ValueError("Qwen4 R3 route offsets do not match packed input_ids")
            routes = routes.values()
        expected = (ids.values().numel(), self.layer_count, self.top_k)
        if routes.shape != expected or routes.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
            raise ValueError(f"Qwen4 R3 expected integer routes {expected}, got {routes.shape} {routes.dtype}")
        # The agent zero-fills the final unobserved token. Static packing adds a suffix.
        if pad_size:
            routes = torch.nn.functional.pad(routes, (0, 0, 0, 0, 0, pad_size))
        self._routes = routes.long()

    def validate_replay(self):
        if len(self._seen) != self.layer_count:
            missing = sorted(set(range(self.layer_count)) - self._seen)
            raise RuntimeError(f"Qwen4 R3 missed decoder gates {missing}")

    def _select(self, index, gate, inputs, output):
        if self._routes is None:
            return None
        logits, weights, native_ids = output
        targets = self._routes[:, index]
        if targets.shape != native_ids.shape:
            raise ValueError(f"Qwen4 R3 gate {index} expected {targets.shape}, got {native_ids.shape}")
        self._seen.add(index)
        missing = (targets == 0).all(dim=-1, keepdim=True) | (targets < 0).any(dim=-1, keepdim=True)
        ids = torch.where(missing, native_ids, targets)
        if gate.norm_topk_prob:
            # Gathering after a full softmax can underflow every replayed expert to zero.
            selected = torch.softmax(logits.gather(-1, ids), dim=-1, dtype=torch.float32)
        else:
            selected = torch.softmax(logits, dim=-1, dtype=torch.float32).gather(-1, ids)
        return logits, selected.to(weights.dtype), ids
