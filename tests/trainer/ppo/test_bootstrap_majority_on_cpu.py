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

from functools import partial

import numpy as np
import pytest

from verl.trainer.ppo.metric_utils import _bootstrap_majority, bootstrap_metric, calc_maj_val


@pytest.mark.parametrize(
    "preds, n",
    [
        (["B", "A", "B", "A"], 2),
        (["A", "B", "A", "C", "B"], 5),
        (["same"] * 7, 4),
        ([1, True, "1", 2, False], 3),
        (list(range(129)), 128),
    ],
)
def test_bootstrap_majority_matches_reference(preds, n):
    # Different values for repeated predictions make the first-occurrence rule observable.
    values = [i / 7 - 0.25 for i in range(len(preds))]
    data = [{"pred": pred, "val": value} for pred, value in zip(preds, values, strict=True)]
    reducer = partial(calc_maj_val, vote_key="pred", val_key="val")
    original_state = np.random.get_state()
    try:
        expected = bootstrap_metric(data, n, [reducer], n_bootstrap=521, seed=17)[0]
        following = np.random.random(5)
        assert _bootstrap_majority(preds, values, n, 521, 17) == expected
        np.testing.assert_array_equal(np.random.random(5), following)
    finally:
        np.random.set_state(original_state)
