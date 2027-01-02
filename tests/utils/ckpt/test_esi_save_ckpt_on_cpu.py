# Copyright 2025 Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import time
from datetime import datetime, timedelta
from unittest import TestCase
from unittest.mock import patch

from verl.utils.misc.fs import should_save_ckpt_esi


class TestShouldSaveCkptEsi(TestCase):
    def setUp(self):
        env_patcher = patch.dict(os.environ, {}, clear=False)
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        os.environ.pop("MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP", None)
        os.environ.pop("SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP", None)

    def test_no_expiration_timestamp(self):
        """Test case when no expiration timestamp is set"""
        self.assertFalse(should_save_ckpt_esi(100))

    def test_mlp_expiration_valid(self):
        """Test valid MLP expiration timestamp requiring save"""
        current_time = time.time()
        os.environ["MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(current_time + 90)
        self.assertTrue(should_save_ckpt_esi(30))  # max_steps_duration=30 seconds

    def test_mlp_expiration_passed(self):
        """Test expired MLP timestamp"""
        current_time = time.time()
        os.environ["MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(current_time - 10)
        self.assertFalse(should_save_ckpt_esi(30))

    def test_mlp_invalid_timestamp(self):
        """Test invalid MLP timestamp format"""
        for bad_value in ("invalid", "nan", "inf", "-inf"):
            os.environ["MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = bad_value
            self.assertFalse(should_save_ckpt_esi(30))

    def test_mlp_expiration_not_reached(self):
        """Test MLP expiration timestamp with insufficient remaining time"""
        current_time = time.time()
        os.environ["MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(current_time + 200)
        self.assertFalse(should_save_ckpt_esi(30))  # max_steps_duration=30

    def test_aws_expiration_not_reached(self):
        """Test AWS expiration timestamp with sufficient remaining time"""
        now = datetime.now()
        expiration = now + timedelta(minutes=100)  # Exceeds 90-minute threshold
        os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(int(expiration.timestamp()))
        self.assertFalse(should_save_ckpt_esi(30 * 60))

    def test_aws_expiration_milliseconds_lifecycle(self):
        """Test AWS SageMaker millisecond timestamps across far, near, redundant, and expired windows."""
        current_time = time.time()
        # Far (> 60 + 30 = 90s remaining) -> False
        os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(int((current_time + 300) * 1000))
        self.assertFalse(should_save_ckpt_esi(30))

        # Near (0 < remaining <= 90s) -> True
        os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(int((current_time + 80) * 1000))
        self.assertTrue(should_save_ckpt_esi(30))

        # Fractional millisecond string with redundant_time (threshold = 60 + 30 + 30 = 120s) -> True
        os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = f"{(current_time + 115) * 1000:.3f}"
        self.assertTrue(should_save_ckpt_esi(30, redundant_time=30))

        # Expired (remaining <= 0) -> False
        os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(int((current_time - 10) * 1000))
        self.assertFalse(should_save_ckpt_esi(30))

    def test_aws_expiration_seconds_compat_and_guards(self):
        """Test backwards-compatible AWS seconds timestamps, expired values, and zero step duration."""
        current_time = time.time()
        # Within threshold in seconds -> True
        os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(int(current_time + 30))
        self.assertTrue(should_save_ckpt_esi(30))

        # Zero max_steps_duration -> False even when remaining < save_ckpt_duration (both s and ms)
        self.assertFalse(should_save_ckpt_esi(0))
        os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(int((current_time + 30) * 1000))
        self.assertFalse(should_save_ckpt_esi(0))

        # Expired in seconds -> False
        os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(int(current_time - 10))
        self.assertFalse(should_save_ckpt_esi(30))

    def test_aws_invalid_timestamp(self):
        """Test malformed or non-finite AWS timestamps safely return False."""
        for bad_value in ("invalid", "nan", "inf", "-inf"):
            os.environ["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = bad_value
            self.assertFalse(should_save_ckpt_esi(30))

    def test_redundant_time(self):
        """Test redundant_time parameter effect"""
        current_time = time.time()
        # Total required: 60+30+30=120 seconds
        os.environ["MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(current_time + 120)
        self.assertTrue(should_save_ckpt_esi(30, redundant_time=30))

    def test_zero_max_steps_duration(self):
        """Test zero max_steps_duration"""
        current_time = time.time()
        os.environ["MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"] = str(current_time + 60)
        self.assertFalse(should_save_ckpt_esi(0))
