# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Built-in :class:`~verl.plugin.platform.p2p.base.P2PEngine` backend implementations.

Backends are intentionally not imported here: NIXL and HIXL depend on optional native libraries
and are loaded lazily by :class:`~verl.plugin.platform.p2p.base.P2PBackendRegistry`.
"""
