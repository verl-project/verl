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
"""The one rule that names the weight-transfer IPC sockets."""


def weight_transfer_socket_path(job_id: str, replica_rank: int, rank: int) -> str:
    """Filesystem path of the IPC socket through which rollout rank ``rank`` of replica
    ``replica_rank`` receives the weights of Ray job ``job_id``.

    The sender (``vLLMRollout``), the receiver inside the vLLM worker and the stale-socket
    cleanup of rollout fault tolerance all go through this rule, so none of them can end up
    naming a socket the others do not know. ``rank`` may be ``"*"``: the result then matches
    every rank of the replica.
    """
    return f"/tmp/rl-colocate-zmq-{job_id}-replica-{replica_rank}-rank-{rank}.sock"
