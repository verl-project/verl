# Copyright 2026 Individual Contributor: Zhibo Zhang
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
"""Deterministic-inference wiring for the SGLang rollout server.

SGLang's deterministic inference seeds every sampling row. A request without its
own ``sampling_seed`` falls back to a fixed default seed, so the ``n`` samples of
one prompt (separate requests with the same input) all decode the same tokens and
GRPO group advantages collapse to zero. The helpers here turn
``rollout.full_determinism`` into SGLang's server flag and give every request a
seed derived only from ``rollout.seed`` and its request id: distinct across the
samples of a group, and identical when the same request is replayed.

Kept free of SGLang/torch imports so the logic can be unit-tested on CPU.
"""

import hashlib
from collections.abc import Mapping, MutableMapping
from typing import Any

# SGLang server args that turn on seeded (deterministic) sampling. ``rl_on_policy_target``
# enables deterministic inference implicitly when SGLang resolves its server args.
SGLANG_DETERMINISTIC_SAMPLING_ARGS = ("enable_deterministic_inference", "rl_on_policy_target")


def apply_full_determinism(engine_kwargs: MutableMapping[str, Any], full_determinism: bool) -> None:
    """Enable SGLang's deterministic inference when ``rollout.full_determinism`` is set.

    An explicit ``engine_kwargs.sglang.enable_deterministic_inference`` wins only if it
    agrees; asking for full determinism while disabling it is a configuration error.
    """
    if not full_determinism:
        return
    explicit = engine_kwargs.get("enable_deterministic_inference", None)
    if explicit is not None and not explicit:
        raise ValueError(
            "rollout.full_determinism=True requires SGLang deterministic inference, but "
            "engine_kwargs.sglang.enable_deterministic_inference is set to False."
        )
    engine_kwargs["enable_deterministic_inference"] = True


def uses_deterministic_sampling(engine_kwargs: Mapping[str, Any]) -> bool:
    """Whether the SGLang server will run seeded sampling with these server args."""
    return any(bool(engine_kwargs.get(key)) for key in SGLANG_DETERMINISTIC_SAMPLING_ARGS)


def derive_sampling_seed(base_seed: int, request_id: str) -> int:
    """Map ``(rollout.seed, request_id)`` to a signed 64-bit SGLang ``sampling_seed``.

    Uses a stable hash rather than ``hash()`` so the seed does not depend on
    ``PYTHONHASHSEED``, the process, or which replica serves the request.
    """
    digest = hashlib.blake2b(f"{int(base_seed)}:{request_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=True)


def inject_sampling_seed(sampling_params: MutableMapping[str, Any], base_seed: int, request_id: str) -> None:
    """Give a request its own seed unless the caller already chose one."""
    if sampling_params.get("sampling_seed") is None:
        sampling_params["sampling_seed"] = derive_sampling_seed(base_seed, request_id)
