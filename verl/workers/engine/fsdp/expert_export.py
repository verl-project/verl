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


def validate_layout(records, endpoints) -> dict[str, tuple[int, ...]] | None:
    """Accept only one complete, static Qwen EP8 replica."""
    if not isinstance(records, list) or len(records) != 8 or len(endpoints) != 8 or len(set(endpoints)) != 8:
        return None
    layout = {}
    blocks = set()
    for record in records:
        if not isinstance(record, (list, tuple)) or len(record) != 2:
            return None
        endpoint, ids = record
        if not isinstance(endpoint, str) or not isinstance(ids, (list, tuple)) or len(ids) != 32:
            return None
        if not all(type(i) is int for i in ids) or ids[0] not in range(0, 256, 32):
            return None
        if list(ids) != list(range(ids[0], ids[0] + 32)):
            return None
        layout[endpoint] = tuple(ids)
        blocks.add(ids[0])
    if set(layout) != set(endpoints) or len(blocks) != 8:
        return None
    return layout
