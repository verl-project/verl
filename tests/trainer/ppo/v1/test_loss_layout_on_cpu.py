# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.protocol import BatchData
from verl.single_controller.base.worker import DispatchInfo
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.microbatch_packing import PackingSpec
from verl.utils.tensor.seqlen_balancing import LEGACY_KK_KEY, build_mini_batch_windows
from verl.workers.engine.utils import prepare_micro_batches
from verl.workers.engine_workers import TrainingWorker

# Equal shard sizes, but model-aware KK changes both the DP split and the first rank's row sizes.
LENGTHS = [37, 57, 75, 7, 68, 45, 6, 47, 79, 14, 52, 10]
HF_CONFIG = SimpleNamespace(hidden_size=16)
CAP = 160
NORM = "seq-mean-token-sum-norm"


class _Trainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


def _plan(loss, *, mesh="actor", update=True, dynamic=True, shuffle=False):
    trainer = _Trainer.__new__(_Trainer)
    trainer.config = OmegaConf.create(
        {"trainer": {"v1": {}}, "actor_rollout_ref": {"rollout": {"n": 1, "log_prob_use_dynamic_bsz": True}}}
    )
    trainer._actor_hf_config = trainer._critic_hf_config = HF_CONFIG
    trainer.global_steps, trainer.local_trigger_step = 1, 0
    model = OmegaConf.create(
        dict(
            ppo_mini_batch_size=6 if shuffle else 12,
            use_dynamic_bsz=dynamic,
            ppo_micro_batch_size_per_gpu=2,
            ppo_epochs=1,
            shuffle=shuffle,
            data_loader_seed=42,
            **loss,
        )
    )
    spec = PackingSpec(max_token_len=CAP)
    infos = [DispatchInfo(dp_rank=d, is_mp_src=True, fwd_packing_spec=spec, bwd_packing_spec=spec) for d in range(2)]
    batch = KVBatchMeta(keys=list(map(str, range(12))), partition_id="test", tags=[{"seq_len": n} for n in LENGTHS])
    with trainer._planned_batch(
        batch,
        worker_group=SimpleNamespace(_dispatch_info={mesh: infos}),
        mesh_name=mesh,
        metrics={},
        logging_prefix=mesh,
        extra_info={},
        model_config=model if update else None,
    ) as view:
        assert not batch.extra_info
        return list(map(int, view.keys)), view.extra_info


def _bypass(loss_type, normalize=True, level="token"):
    correction = dict(loss_type=loss_type, rollout_is=level, rollout_is_batch_normalize=normalize)
    return dict(policy_loss=dict(loss_mode="bypass_mode", rollout_correction=correction))


@pytest.mark.parametrize(
    ("mesh", "loss"),
    [
        ("actor", dict(policy_loss=dict(loss_mode="geo_mean"))),
        ("actor", dict(policy_loss=dict(loss_mode="clip_cov"))),
        ("actor", dict(policy_loss=dict(loss_mode="kl_cov"))),
        ("actor", dict(policy_loss=dict(loss_mode="dppo_tv"), loss_agg_mode=NORM)),
        ("train", dict(loss_agg_mode=NORM, loss_scale_factor=None)),
        ("actor", _bypass("reinforce")),
        ("actor", _bypass("reinforce", level="sequence")),
    ],
)
def test_local_statistics_preserve_legacy_controller_and_worker_order(mesh, loss):
    order, meta = _plan(loss, mesh=mesh)
    assert BatchData.DP_CHUNK_SIZES_KEY not in meta
    assert order == [1, 2, 5, 6, 9, 10, 0, 3, 4, 7, 8, 11]
    # Golden rows from the upstream controller + dynamic splitter, including tie-breaking after alignment.
    for alignment, expected in (
        (1, [[[2, 5, 6], [1, 9, 10]], [[4, 7, 11], [0, 3, 8]]]),
        (4, [[[1, 5, 6, 9], [2, 10]], [[0, 3, 8], [4, 7, 11]]]),
    ):
        for ids, rows in zip((order[:6], order[6:]), expected, strict=True):
            inputs = tu.nested_tensor_from_tensor_list([torch.zeros(LENGTHS[i]) for i in ids])
            data = TensorDict({"input_ids": inputs, "sample": torch.tensor(ids)}, batch_size=[6])
            for key, value in meta.items():
                tu.assign_non_tensor_data(data, key, value)
            worker = SimpleNamespace(engine=SimpleNamespace(get_data_parallel_size=lambda: 2))
            batches, count = TrainingWorker._make_mini_batches(worker, data)
            assert count == 1
            batch = next(batches)
            tu.assign_non_tensor(batch, max_token_len_per_gpu=CAP)
            micro, _ = prepare_micro_batches(batch, hf_config=HF_CONFIG, sequence_length_alignment=alignment)
            assert [mb["sample"].tolist() for mb in micro] == rows


@pytest.mark.parametrize(
    "loss",
    [
        {},
        dict(loss_agg_mode="seq-mean-token-mean"),
        dict(loss_agg_mode=NORM, loss_scale_factor=128),
        _bypass("ppo_clip"),
        _bypass("reinforce", normalize=False),
        _bypass("reinforce", level=None),
    ],
)
def test_other_losses_keep_prepacking(loss):
    _, meta = _plan(loss)
    assert BatchData.DP_CHUNK_SIZES_KEY in meta and LEGACY_KK_KEY not in meta


def test_inference_and_static_update_do_not_request_worker_kk():
    loss = dict(policy_loss=dict(loss_mode="clip_cov"))
    _, infer = _plan(loss, update=False)
    assert BatchData.DP_CHUNK_SIZES_KEY in infer and LEGACY_KK_KEY not in infer
    order, static = _plan(loss, dynamic=False)
    assert order == [1, 2, 5, 6, 9, 10, 0, 3, 4, 7, 8, 11]
    assert LEGACY_KK_KEY not in static


def test_shuffled_window_order_is_not_original_global_index_order():
    order, meta = _plan(dict(policy_loss=dict(loss_mode="geo_mean")), shuffle=True)
    assert meta["global_mini_batch_sizes"] == [6, 6]
    windows = build_mini_batch_windows([[i] for i in range(12)], 6, shuffle_seed=[42, 1, 0])
    for start, window in zip((0, 3), windows, strict=True):
        first, second = order[start : start + 3], order[start + 6 : start + 9]
        assert sorted(first + second) == sorted(window)
        assert first == sorted(first, key=window.index)
        assert second == sorted(second, key=window.index)
