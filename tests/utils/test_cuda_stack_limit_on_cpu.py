# Copyright 2026 the verl contributors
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

import sys
import unittest
from unittest.mock import MagicMock, patch

from verl.utils.profiler import memory_utils


class TestCudaStackLimit(unittest.TestCase):
    def test_no_cuda_initialization(self):
        with patch.object(memory_utils.torch.cuda, "is_initialized", return_value=False):
            self.assertIsNone(memory_utils.get_cuda_stack_limit())

    def test_restore_only_after_growth(self):
        bindings = MagicMock()
        driver = bindings.driver
        success = driver.CUresult.CUDA_SUCCESS
        driver.cuCtxSetLimit.return_value = (success,)
        with (
            patch.dict(sys.modules, {"cuda.bindings": bindings}),
            patch.object(memory_utils.torch.version, "cuda", "12.8"),
            patch.object(memory_utils.torch.cuda, "is_initialized", return_value=True),
        ):
            for result in [(success, 512), (success, 1024), (1, 2048)]:
                driver.cuCtxGetLimit.return_value = result
                memory_utils.restore_cuda_stack_limit(1024)
            driver.cuCtxSetLimit.assert_not_called()
            driver.cuCtxGetLimit.return_value = (success, 2048)
            memory_utils.restore_cuda_stack_limit(1024)
            driver.cuCtxSetLimit.assert_called_once_with(driver.CUlimit.CU_LIMIT_STACK_SIZE, 1024)
