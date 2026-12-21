# Copyright 2026 Individual Contributor: Li-Jicheng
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

import re
from pathlib import Path

import yaml

WORKFLOW_PATH = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "doc-review.yml"
COMMIT_SHA_REF = re.compile(r"@[0-9a-f]{40}$")
EXACT_RELEASE = re.compile(r"^\d+\.\d+\.\d+$")


def _load_workflow():
    with WORKFLOW_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _iter_steps(workflow):
    for job in (workflow.get("jobs") or {}).values():
        yield from job.get("steps", [])


def _effective_permissions(workflow):
    top_level = workflow.get("permissions")
    for job in (workflow.get("jobs") or {}).values():
        yield job.get("permissions", top_level)


def test_doc_review_actions_are_pinned_to_commit_shas():
    workflow = _load_workflow()
    action_refs = [step["uses"] for step in _iter_steps(workflow) if step.get("uses")]
    assert action_refs, "doc-review workflow defines no actions"
    for ref in action_refs:
        if ref.startswith("./"):
            continue
        assert COMMIT_SHA_REF.search(ref), f"unpinned action in doc-review.yml: {ref}"

    ocr_step = next(
        step for step in _iter_steps(workflow) if step.get("uses", "").startswith("alibaba/open-code-review@")
    )
    ocr_version = str(ocr_step.get("with", {}).get("ocr_version", ""))
    assert EXACT_RELEASE.match(ocr_version), (
        f"doc-review must pin ocr_version to an exact release instead of {ocr_version!r}"
    )


def test_doc_review_permissions_are_least_privilege():
    workflow = _load_workflow()
    for permissions in _effective_permissions(workflow):
        assert isinstance(permissions, dict), "doc-review must declare explicit permissions"
        assert permissions.get("contents") != "write", "doc-review must not have contents: write"
        assert permissions.get("actions") != "write", "doc-review must not have actions: write"
        assert permissions.get("pull-requests") == "write", "doc-review needs pull-requests: write to post reviews"


def test_doc_review_checkout_discards_persisted_credentials():
    workflow = _load_workflow()
    checkouts = [step for step in _iter_steps(workflow) if step.get("uses", "").startswith("actions/checkout@")]
    assert checkouts, "doc-review workflow has no checkout step"
    for step in checkouts:
        assert step.get("with", {}).get("persist-credentials") is False, (
            "checkout in doc-review.yml must set persist-credentials: false"
        )
