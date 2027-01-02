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

"""Bounded process lifetimes for checkpoint failure and recovery tests."""

import time
from contextlib import contextmanager
from multiprocessing.connection import wait


@contextmanager
def running_children(*children):
    """Reap every child, including when a later start or assertion fails."""
    started = []
    try:
        for child in children:
            child.start()
            started.append(child)
        yield
    finally:
        for child in started:
            if child.is_alive():
                child.terminate()
        for child in started:
            child.join(timeout=5)
            if child.is_alive():
                child.kill()
                child.join(timeout=5)


def receive_ready(proc, conn, timeout=60):
    """Report either a readiness timeout or a premature exit with the child's status."""
    if not conn.poll(timeout):
        raise AssertionError(f"{proc.name} readiness timed out after {timeout}s (exitcode={proc.exitcode})")
    try:
        return conn.recv()
    except EOFError as exc:
        proc.join(timeout=2)
        raise AssertionError(f"{proc.name} exited before readiness (exitcode={proc.exitcode})") from exc


def run_phase(children, timeout=180):
    """Fail as soon as a rank exits abnormally, with a single deadline for the phase."""
    with running_children(*children):
        deadline = time.monotonic() + timeout
        pending = {p.sentinel: p for p in children}
        while pending:
            ready = wait(pending, timeout=max(0, deadline - time.monotonic()))
            assert ready, f"Phase timed out after {timeout}s waiting for {[p.name for p in pending.values()]}"
            for sentinel in ready:
                child = pending.pop(sentinel)
                child.join(timeout=1)
                assert child.exitcode == 0, f"{child.name} failed (exitcode={child.exitcode})"
