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
import socket
import subprocess
import sys
from pathlib import Path

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


@ray.remote(num_cpus=1)
def setup_worker(setup_script: str, cache_repo: str, work_repo: str) -> str:
    hostname = socket.gethostname()
    print(f"Starting worker setup on {hostname}", flush=True)
    subprocess.run(["bash", setup_script, cache_repo, work_repo, "worker"], check=True)
    return hostname


def setup_workers(cache_repo: str, work_repo: str, expected_workers: int) -> None:
    ray.init(address="auto")
    # The Ascend RayJob template assigns zero CPUs to the head.
    workers = [node for node in ray.nodes() if node.get("Alive") and node.get("Resources", {}).get("CPU", 0) > 0]
    for node in workers:
        print(f"Worker {node['NodeID']} at {node.get('NodeManagerAddress')}: {node['Resources']}", flush=True)
    if len(workers) != expected_workers:
        raise RuntimeError(f"Expected {expected_workers} workers, found {len(workers)}")

    setup_script = str(Path(__file__).resolve().with_name("setup_node.sh"))
    tasks = [
        setup_worker.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False)
        ).remote(setup_script, cache_repo, work_repo)
        for node in workers
    ]
    print(f"Worker setup completed on {ray.get(tasks)}", flush=True)


if __name__ == "__main__":
    setup_workers(sys.argv[1], sys.argv[2], int(sys.argv[3]))
