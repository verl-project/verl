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


import re
from collections import Counter
from dataclasses import dataclass, field

from verl.workers.rollout.base import RolloutLayout

_EXPERT_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?=\.)")
_EXPERT_OUTPUT = re.compile(r"\.experts\.\d+\.(?:gate|up|down)_proj\.(weight|weight_scale)$")


@dataclass
class ExpertExportPlan:
    """Static routing information for the receiver paired with one colocated trainer."""

    layout: RolloutLayout
    num_experts: dict[int, int]
    candidates: int = 0
    selected: int = 0
    fallbacks: Counter = field(default_factory=Counter)
    emitted: Counter = field(default_factory=Counter)

    def ids_for(self, name: str, count: int) -> list[int] | range:
        """Only filter packed tensors with a known layer and matching expert dimension."""
        # Both the FSDP unfuser and CT's packed path call this once per packed tensor.
        # Count gate/up as two projections, not one packed parameter.
        projection = name.removesuffix(".weight").rpartition(".experts.")[2]
        if projection not in ("gate_up_proj", "down_proj"):
            self.fallbacks["unsupported_name"] += 1
            return range(count)
        projections = 2 if projection == "gate_up_proj" else 1
        self.candidates += count * projections
        layers = _EXPERT_LAYER.findall(name)
        layer = int(layers[0]) if len(layers) == 1 else None
        if layer not in self.num_experts:
            self.fallbacks["unknown_or_ambiguous_layer"] += 1
        elif self.num_experts[layer] != count:
            self.fallbacks["expert_count_mismatch"] += 1
        else:
            ids = self.layout.local_experts[layer]
            self.selected += len(ids) * projections
            return ids
        self.selected += count * projections
        return range(count)

    def track_outputs(self, weights):
        """Count actual wire keys as they are consumed, without retaining any tensors."""
        for name, tensor in weights:
            if ".experts." in name:
                match = _EXPERT_OUTPUT.search(name)
                self.emitted[match[1] if match else "other"] += 1
            yield name, tensor


def validate_layout(records, endpoints) -> dict[tuple[str, str], ExpertExportPlan] | None:
    """Match node-local IPC receivers and verify a full logical partition per layer and replica."""
    size = len(endpoints)
    if size < 2 or len(set(endpoints)) != size or not isinstance(records, (list, tuple)) or len(records) != size:
        return None
    plans = {}
    ranks = set()
    owners = {}
    counts = None
    for record in records:
        if not isinstance(record, dict):
            return None
        endpoint = (record.get("node"), record.get("ipc"))
        if not all(isinstance(key, str) and key for key in endpoint) or endpoint not in endpoints or endpoint in plans:
            return None
        raw = record.get("layout")
        sizes = record.get("num_experts")
        if not isinstance(raw, dict) or "ep_rank" not in raw or not isinstance(sizes, dict) or not sizes:
            return None
        try:
            layout = RolloutLayout.from_dict(raw)
            sizes = {int(k): v for k, v in sizes.items()}
        except (AttributeError, TypeError, ValueError):
            return None
        rank = layout.ep_rank
        if layout.pp_size != 1 or layout.ep_size != size:
            return None
        if type(rank) is not int or not 0 <= rank < size or rank in ranks:
            return None
        ranks.add(rank)
        if counts is None:
            counts = sizes
        if sizes != counts or layout.local_experts.keys() != counts.keys():
            return None
        for layer, ids in layout.local_experts.items():
            n = counts[layer]
            if layer < 0 or type(n) is not int or n <= 0 or not ids:
                return None
            seen = owners.setdefault(layer, set())
            for expert in ids:
                if type(expert) is not int or not 0 <= expert < n or expert in seen:
                    return None
                seen.add(expert)
            # Match the full export order, including round-robin and uneven placements.
            ids.sort()
        plans[endpoint] = ExpertExportPlan(layout, counts)
    if any(len(ids) != counts[layer] for layer, ids in owners.items()):
        return None
    return plans
