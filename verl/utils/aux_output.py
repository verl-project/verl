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

# (object_key, start_token, end_token)
AuxSpan = tuple[str, int, int]

ROLLOUT_AUX_SLOT = "__aux_rollout__"
TEACHER_AUX_SLOT = "__aux_teacher__"

__all__ = ["AuxSpan", "ROLLOUT_AUX_SLOT", "TEACHER_AUX_SLOT", "clip_aux_spans", "stitch_aux_spans"]


def clip_aux_spans(spans: list[AuxSpan], end: int, start: int = 0) -> list[AuxSpan]:
    clipped: list[AuxSpan] = []
    for object_key, span_start, span_end in spans:
        if span_start >= end:
            break
        if span_end <= start:
            continue
        clipped.append((object_key, max(span_start, start), min(span_end, end)))
    return clipped


def stitch_aux_spans(previous: list[AuxSpan] | None, incoming: list[AuxSpan]) -> list[AuxSpan]:
    if not previous:
        return list(incoming)

    covered_end = previous[-1][2]
    stitched = list(previous)
    for object_key, span_start, span_end in incoming:
        if span_end > covered_end:
            stitched.append((object_key, max(span_start, covered_end), span_end))
    return stitched
