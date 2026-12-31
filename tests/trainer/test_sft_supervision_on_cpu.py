# Copyright 2026 Amazon.com Inc and/or its affiliates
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

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from verl.trainer import sft_trainer, sft_trainer_ray
from verl.trainer.utils.sft import validate_sft_batch
from verl.utils.tensor import tensordict_utils as tu


@pytest.mark.parametrize("driver", ["spmd", "ray"])
@pytest.mark.parametrize("phase", ["train", "validation"])
@pytest.mark.parametrize("pad_mode", ["right", "no_padding"])
def test_empty_sft_batch_rejected_before_worker_dispatch(monkeypatch, driver, phase, pad_mode):
    module = sft_trainer if driver == "spmd" else sft_trainer_ray
    monkeypatch.setattr(module, "Tracking", lambda **kwargs: SimpleNamespace(log=lambda *args, **kwargs: None))
    if driver == "spmd":
        monkeypatch.setattr(module, "aggressive_empty_cache", lambda **kwargs: None)
        monkeypatch.setattr(module, "log_gpu_memory_usage", lambda *args, **kwargs: None)

    def batch(supervised):
        tensors = {
            "input_ids": torch.ones(1, 3, dtype=torch.long),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "loss_mask": torch.tensor([[0, 0, int(supervised)]]),
        }
        if pad_mode == "no_padding":
            tensors = {
                key: torch.nested.as_nested_tensor(list(value.unbind()), layout=torch.jagged)
                for key, value in tensors.items()
            }
        return tensors

    calls = []

    def train_batch(data):
        calls.append("train")
        assert phase != "train", "Empty training batch reached the worker"
        output = tu.get_tensordict(
            tensor_dict={}, non_tensor_dict={"metrics": {"loss": 1.0, "grad_norm": 0.0, "lr": 0.1, "mfu": 0.0}}
        )
        return SimpleNamespace(get=lambda: output) if driver == "ray" else output

    def infer_batch(data):
        calls.append("validation")
        pytest.fail("Empty validation batch reached the worker")

    # Exercise the real driver loop with a recording worker boundary; no model or Ray cluster is needed.
    trainer = object.__new__(module.SFTTrainer)
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "project_name": "test",
                "experiment_name": "empty-supervision",
                "logger": [],
                "total_epochs": 1,
                "balance_batch": False,
            },
            "model": {"use_remove_padding": pad_mode == "no_padding"},
            "data": {
                "use_dynamic_bsz": False,
                "max_token_len_per_gpu": 3,
                "micro_batch_size_per_gpu": 1,
                "pad_mode": pad_mode,
            },
        }
    )
    trainer.engine = SimpleNamespace(
        is_mp_src_rank_with_outputs=lambda: False,
        get_data_parallel_group=lambda: None,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_size=lambda: 1,
    )
    trainer.training_client = SimpleNamespace(
        train_batch=train_batch, infer_batch=infer_batch, step_profile=lambda: None
    )
    trainer.model_config = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    trainer.train_sampler = SimpleNamespace(set_epoch=lambda **kwargs: None)
    trainer.train_dataloader = [batch(phase == "validation")]
    trainer.val_dataloader = [batch(False)] if phase == "validation" else None
    trainer.resume_global_step = 0
    trainer.steps_per_epoch = trainer.total_training_steps = trainer.global_batch_size = 1
    trainer.start_profile_step = trainer.end_profile_step = trainer.test_freq = trainer.save_freq = -1
    trainer.rank = 0
    trainer.device_name = "cpu"

    with pytest.raises(ValueError, match="no supervised tokens"):
        trainer.fit()

    assert calls == (["train"] if phase == "validation" else [])


def _check_supervision_on_pipeline_ranks(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        # Two pipeline stages, each with a pair of data-parallel replicas.
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        for nested in [False, True]:
            for global_has_targets in [False, True]:
                mask = torch.tensor([[0, 0, int(global_has_targets and rank % 2 == 1)]])
                if nested:
                    mask = torch.nested.as_nested_tensor(list(mask.unbind()), layout=torch.jagged)
                if global_has_targets:
                    validate_sft_batch(mask, dp_group=groups[rank // 2], device="cpu")
                else:
                    with pytest.raises(ValueError, match="no supervised tokens"):
                        validate_sft_batch(mask, dp_group=groups[rank // 2], device="cpu")
                # Every stage and replica must complete the same decision.
                dist.barrier()
    finally:
        dist.destroy_process_group()


def test_sft_supervision_agrees_across_pipeline_and_data_parallel_ranks(tmp_path):
    mp.spawn(_check_supervision_on_pipeline_ranks, args=(f"file://{tmp_path / 'gloo'}",), nprocs=4, join=True)
