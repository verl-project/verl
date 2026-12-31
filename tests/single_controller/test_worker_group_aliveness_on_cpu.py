# Copyright 2026 Individual Contributor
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

import threading

from verl.single_controller.base import worker_group


def test_worker_aliveness_check_reuses_live_thread_and_restarts_after_exit(monkeypatch):
    group = worker_group.WorkerGroup(resource_pool=None)
    stop = threading.Event()
    intervals = []

    def monitor(workers, is_alive, gap_time):
        intervals.append(gap_time)
        stop.wait(timeout=10)

    monkeypatch.setattr(worker_group, "check_workers_alive", monitor)
    group.start_worker_aliveness_check(1)
    first = group._checker_thread
    try:
        group.start_worker_aliveness_check(2)
        assert group._checker_thread is first
        assert first.is_alive()
    finally:
        stop.set()
        first.join(timeout=5)

    assert not first.is_alive()
    group.start_worker_aliveness_check(3)
    group._checker_thread.join(timeout=5)
    assert intervals == [1, 3]
