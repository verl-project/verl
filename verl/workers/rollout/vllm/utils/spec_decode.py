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
"""Normalize per-request speculative decoding counters across vLLM versions."""


def extract_spec_decode_counters(output) -> dict[str, int]:
    """Prefer native completion statistics, then try the legacy request fields."""
    outputs = getattr(output, "outputs", None)
    stats = getattr(outputs[0], "spec_decode_metrics", None) if outputs else None
    if hasattr(stats, "to_dict"):
        stats = stats.to_dict()
    if isinstance(stats, dict):
        drafts = stats.get("num_draft_tokens")
        accepts = stats.get("num_accepted_draft_tokens", stats.get("num_accepted_tokens"))
        verifies = stats.get("num_spec_steps", stats.get("num_verify_steps"))
    else:
        drafts = getattr(stats, "num_draft_tokens", None)
        histogram = getattr(stats, "histogram", None)
        if histogram is not None:
            # Bin zero counts verification steps that accepted no drafts.
            accepts = sum(i * n for i, n in enumerate(histogram))
            verifies = sum(histogram)
        else:
            accepts = getattr(stats, "num_accepted_draft_tokens", None)
            verifies = getattr(stats, "num_spec_steps", None)

    if None in (drafts, accepts, verifies):
        legacy = getattr(getattr(output, "metrics", None), "request_spec_decode_stats", None)
        drafts = getattr(legacy, "num_draft_tokens", None)
        accepts = getattr(legacy, "num_accepted_tokens", None)
        verifies = getattr(legacy, "num_verify_steps", None)
    if None in (drafts, accepts, verifies):
        return {}
    return {
        "spec_num_draft_tokens": int(drafts),
        "spec_num_accepted_tokens": int(accepts),
        "spec_num_verify_steps": int(verifies),
    }
