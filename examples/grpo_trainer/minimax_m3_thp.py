# Copyright 2026 Individual Contributor
# Copyright 2026 verl contributors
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

"""Ray worker setup for MiniMax M3 training on Linux."""

import ctypes
import os


def disable_thp():
    """Disable transparent huge pages for this worker and its children only."""
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_thp_disable, pr_get_thp_disable = 41, 42
    if libc.prctl(pr_set_thp_disable, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    if libc.prctl(pr_get_thp_disable, 0, 0, 0, 0) != 1:
        raise RuntimeError("Failed to disable transparent huge pages in Ray worker")
