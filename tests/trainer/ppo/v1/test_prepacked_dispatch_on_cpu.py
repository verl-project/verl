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
"""Cold-mesh integration tests from PPO dispatch selection to the rows consumed by each engine."""

import os
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import BatchMeta, KVBatchMeta

from verl.protocol import BatchData
from verl.single_controller.base.decorator import MAGIC_ATTR
from verl.single_controller.base.worker_group import WorkerGroup
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1 import trainer_base
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.distributed import ray_utils
from verl.utils.misc import transferqueue_utils as tq_bridge
from verl.utils.tensor import tensordict_utils as tu
from verl.workers import engine_workers
from verl.workers.engine import BaseEngine, EngineRegistry, prepacked
from verl.workers.engine.utils import prepare_micro_batches
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker

_PLAN_FIELDS = {
    BatchData.DP_CHUNK_SIZES_KEY,
    BatchData.DP_RANK_EXTRA_INFO_KEY,
    "prepacked_global_token_nums",
    "prepacked_micro_batch_sizes",
    "local_prepacked_micro_batch_sizes",
}


class _ProbeEngine(BaseEngine):
    """CPU engine double. Preparation uses execution defaults, never the controller's published spec."""

    def __init__(self, *, engine_config, model_config, **_):
        self.engine_config, self.model_config = engine_config, model_config
        self.rank = int(os.environ["RANK"])
        self.windows = []
        self.disable_adapter_calls = 0

    def initialize(self):
        self.module = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=8, hidden_size=128))

    def get_packing_specs(self, **_):
        c = self.engine_config
        return self._build_packing_specs(
            sp_size=c.sp, pp_size=c.pp, num_batches_divided_by=c.divisor, min_num_micro_batch=c.min_rows
        )

    def get_data_parallel_rank(self):
        return self.rank % 2

    def get_data_parallel_size(self):
        return 2

    def get_data_parallel_group(self):
        return None

    def is_mp_src_rank(self):
        return self.rank < 2

    def is_mp_src_rank_with_outputs(self):
        return self.rank // 2 == self.engine_config.pp - 1

    def disable_adapter(self):
        self.disable_adapter_calls += 1
        return nullcontext()

    def forward_backward_batch(self, data, loss_function=None, forward_only=False):
        c = self.engine_config
        tu.assign_non_tensor_data(data, "sp_size", c.sp)
        rows, _ = prepare_micro_batches(data, num_batches_divided_by=c.divisor, min_num_micro_batch=c.min_rows)
        self.windows.append(
            (
                prepacked.SIZES in data.keys(),
                [row["sample_id"].tolist() for row in rows],
            )
        )
        return {"metrics": {}, "model_output": {}}

    def train_mode(self, **kwargs):
        return nullcontext()

    eval_mode = train_mode

    def optimizer_zero_grad(self):
        pass

    def optimizer_step(self):
        pass

    def lr_scheduler_step(self):
        pass


class _WorkersPrepared(Exception):
    """Stop at the tested boundary, before trainer metric calculation / log-prob writeback."""


class _AtUpdateVote(Exception):
    """Suspend a simulated rank at the numeric MAX vote, before it can enter train_mode."""


class _LocalGroup(WorkerGroup):
    def __init__(self, role, config, monkeypatch):
        super().__init__(resource_pool=None)
        if role == Role.Critic:
            pp = config.engine_config.pp
        else:
            pp = config.ref.engine.pp if role == Role.RefPolicy else config.actor.engine.pp
        monkeypatch.setenv("WORLD_SIZE", str(pp * 2))
        for rank in range(pp * 2):
            monkeypatch.setenv("RANK", str(rank))
            if role == Role.Critic:
                worker = TrainingWorker(config=deepcopy(config))
                worker.set_loss_fn(lambda *a, **kw: None)
                worker.reset()
            else:
                worker = ActorRolloutRefWorker(config=deepcopy(config), role=str(role))
                worker.init_model()  # TrainingWorker registers "train"; init_model must publish under its outer role.
            self._workers.append(worker)
        self.rpc = None

    def _query_dispatch_info(self, mesh_name):
        return [w._query_dispatch_info(mesh_name) for w in self._workers]

    def dispatch(self, name, batch):
        self.rpc = (name, batch)
        method = getattr(type(self._workers[0]), name)
        dispatch = getattr(method, MAGIC_ATTR)["dispatch_mode"]["dispatch_fn"]
        (shards,), _ = dispatch(self, batch)
        ranks = list(zip(self._workers, shards, strict=True))
        with pytest.MonkeyPatch.context() as patch:
            if name in ("update_actor", "train_mini_batch") and BatchData.DP_RANK_EXTRA_INFO_KEY in batch.extra_info:
                # First reach the collective on every physical rank; don't synthesize peers from one DP shard.
                def suspend(status):
                    raise _AtUpdateVote(status)

                patch.setattr(prepacked, "_vote_max", suspend)
                reports = []
                for worker, shard in ranks:
                    with pytest.raises(_AtUpdateVote) as pending:
                        getattr(worker, name)(shard)
                    reports.append(pending.value.args[0])

                local_reports = iter(reports)
                assert all(len(status) == 7 for status in reports)
                reduced = list(map(max, zip(*reports, strict=True)))

                def vote(status):
                    assert status == next(local_reports)
                    return reduced

                patch.setattr(prepacked, "_vote_max", vote)
            for worker, shard in ranks:
                getattr(worker, name)(shard)
        raise _WorkersPrepared

    def compute_ref_log_prob(self, batch):
        self.dispatch("compute_ref_log_prob", batch)

    def compute_log_prob(self, batch):
        self.dispatch("compute_log_prob", batch)

    def update_actor(self, batch):
        self.dispatch("update_actor", batch)

    def infer_batch(self, batch):
        self.dispatch("infer_batch", batch)

    def train_mini_batch(self, batch):
        self.dispatch("train_mini_batch", batch)

    @property
    def engines(self):
        if isinstance(self._workers[0], TrainingWorker):
            return [worker.engine for worker in self._workers]
        role = "ref" if self.rpc[0] == "compute_ref_log_prob" else "actor"
        return [getattr(worker, role).engine for worker in self._workers]


class _Trainer(PPOTrainer):
    def on_sample_end(self, sample):
        raise NotImplementedError

    def on_step_end(self):
        raise NotImplementedError


@pytest.fixture
def cluster(monkeypatch):
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setattr(EngineRegistry, "new", _ProbeEngine)
    monkeypatch.setattr(engine_workers, "initialize_global_process_group_ray", lambda **_: None)
    monkeypatch.setattr(engine_workers, "set_numa_affinity", lambda: None)
    monkeypatch.setattr(engine_workers, "aggressive_empty_cache", lambda **_: None)
    monkeypatch.setattr(engine_workers, "omega_conf_to_dataclass", lambda cfg, **_: deepcopy(cfg) if cfg else None)
    monkeypatch.setattr(engine_workers.CheckpointEngineRegistry, "new", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine_workers, "dispatch_rollout_weight_quantizer", lambda **_: None)
    monkeypatch.setattr(engine_workers, "init_device_mesh", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine_workers, "get_rollout_class", lambda *args: SimpleNamespace)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: int(os.environ["RANK"]))
    # train_mini_batch gathers token counts for MFU; no distributed metrics or optimizer is under test.
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda dst, value, group: dst.__setitem__(0, value))
    monkeypatch.setattr(TrainingWorker, "_postprocess_output", lambda *a, **kw: tu.get_tensordict({}, {"metrics": {}}))
    monkeypatch.setattr(ray_utils, "parallel_put", lambda shards, **_: shards)

    # Mock only storage I/O: production BatchData.chunk and TQ bridge propagate rank-local and common metadata.
    lengths = {}

    async def retrieve(keys, partition_id, create):
        return BatchMeta(global_indexes=[int(k) for k in keys], partition_ids=[partition_id] * len(keys))

    async def read(meta):
        ids = meta.global_indexes
        tokens = tu.nested_tensor_from_tensor_list([torch.full((lengths[i],), i) for i in ids])
        return TensorDict({"input_ids": tokens, "sample_id": torch.tensor(ids)}, batch_size=[len(ids)])

    client = SimpleNamespace(async_kv_retrieve_meta=retrieve, async_get_data=read)
    monkeypatch.setattr(tq_bridge, "TQ_INITIALIZED", True)
    monkeypatch.setattr(tq_bridge.tq, "get_client", lambda: client)

    def create(
        *,
        actor_dynamic=True,
        ref_dynamic=True,
        lora=False,
        colocated=False,
        pp=1,
        seq_lens=(4,) * 16,
        use_critic=False,
        critic_mini_batch_size=None,
    ):
        n = len(seq_lens)
        lengths.update(enumerate(seq_lens))
        actor_engine = dict(
            strategy="cpu",
            forward_only=False,
            sp=2,
            pp=pp,
            divisor=4 if pp == 4 else 1,
            min_rows=pp,
            max_token_len_per_gpu=None,
        )
        cfg = OmegaConf.create(
            {
                "trainer": {"v1": {}, "critic_warmup": 0},
                "actor_rollout_ref": {
                    "model": {"lora_rank": 1 if lora else 0, "lora": {}},
                    "actor": {
                        "engine": actor_engine,
                        "optim": {},
                        "checkpoint": {},
                        "strategy": "cpu",
                        "use_dynamic_bsz": actor_dynamic,
                        "ppo_max_token_len_per_gpu": 4,
                        "ppo_micro_batch_size_per_gpu": 1,
                        "ppo_mini_batch_size": n // 2,
                        "policy_loss": {},
                        "shuffle": False,
                        "ppo_epochs": 1,
                        "entropy_coeff": 0.0,
                        "calculate_entropy": False,
                    },
                    "ref": {
                        "engine": {
                            **actor_engine,
                            "forward_only": True,
                            "sp": 1,
                            "pp": 1,
                            "divisor": 1,
                            "min_rows": 1,
                        },
                        "optim": {},
                        "checkpoint": {},
                        "log_prob_use_dynamic_bsz": ref_dynamic,
                        "log_prob_max_token_len_per_gpu": 4,
                        "log_prob_micro_batch_size_per_gpu": 1,
                    },
                    "rollout": {
                        "name": "cpu",
                        "mode": "async",
                        "load_format": "dummy",
                        "tensor_model_parallel_size": 1,
                        "data_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                        "n": 1,
                        "temperature": 1.0,
                        "log_prob_use_dynamic_bsz": actor_dynamic,
                        "log_prob_max_token_len_per_gpu": 8,
                        "log_prob_micro_batch_size_per_gpu": 1,
                        "checkpoint_engine": {
                            "backend": "cpu",
                            "update_weights_bucket_megabytes": 1,
                            "engine_kwargs": {},
                            "custom_backend_module": None,
                        },
                    },
                },
                "critic": {
                    "ppo_mini_batch_size": critic_mini_batch_size or n // 2,
                    "shuffle": False,
                    "ppo_epochs": 1,
                    "use_dynamic_bsz": True,
                    "ppo_micro_batch_size_per_gpu": 1,
                },
                "algorithm": {},
            }
        )
        trainer = _Trainer.__new__(_Trainer)
        trainer.config, trainer.global_steps, trainer.local_trigger_step = cfg, 1, 0
        trainer.use_reference_policy, trainer.ref_in_actor, trainer.use_critic = True, lora, use_critic
        trainer.tokenizer = SimpleNamespace(eos_token_id=0)
        actor_role = Role.ActorRollout if lora else Role.ActorRolloutRef if colocated else Role.Actor
        trainer.actor_rollout_wg = _LocalGroup(actor_role, cfg.actor_rollout_ref, monkeypatch)
        if colocated or lora:
            trainer.ref_policy_wg = trainer.actor_rollout_wg
        else:
            trainer.ref_policy_wg = _LocalGroup(Role.RefPolicy, cfg.actor_rollout_ref, monkeypatch)
        if use_critic:
            critic_worker_cfg = SimpleNamespace(
                model_type="value_model",
                model_config=OmegaConf.create({}),
                engine_config=SimpleNamespace(
                    strategy="cpu",
                    forward_only=False,
                    use_dynamic_bsz=True,
                    infer_max_token_len_per_gpu=8,
                    max_token_len_per_gpu=4,
                    infer_micro_batch_size_per_gpu=1,
                    micro_batch_size_per_gpu=1,
                    use_fused_kernels=False,
                    sp=1,
                    pp=1,
                    divisor=1,
                    min_rows=1,
                ),
                optimizer_config=SimpleNamespace(),
                checkpoint_config=SimpleNamespace(),
                profiler_config=None,
            )
            trainer.critic_wg = _LocalGroup(Role.Critic, critic_worker_cfg, monkeypatch)
        batch = KVBatchMeta(
            partition_id="train", keys=list(map(str, range(n))), tags=[{"seq_len": s} for s in seq_lens], extra_info={}
        )
        return trainer, batch

    return create


def _run(entry, batch):
    keys, tags = list(batch.keys), deepcopy(batch.tags)
    with pytest.raises(_WorkersPrepared):
        entry(batch, metrics={})
    assert (batch.keys, batch.tags) == (keys, tags)
    assert _PLAN_FIELDS.isdisjoint(batch.extra_info)


def _check(group, batch, *, name, marked, rows, expected_windows=None):
    method, wire = group.rpc
    assert method == name
    if marked:
        assert wire is not batch
        assert BatchData.DP_CHUNK_SIZES_KEY in wire.extra_info
        start = 0
        for dp, (count, meta) in enumerate(
            zip(
                wire.extra_info[BatchData.DP_CHUNK_SIZES_KEY],
                wire.extra_info[BatchData.DP_RANK_EXTRA_INFO_KEY],
                strict=True,
            )
        ):
            actual = [cells for _, cells in group.engines[dp].windows]
            declared = (
                meta["local_prepacked_micro_batch_sizes"]
                if name in ("update_actor", "train_mini_batch")
                else [meta["prepacked_micro_batch_sizes"]]
            )
            assert [[len(row) for row in cells] for cells in actual] == declared
            assert [i for cells in actual for row in cells for i in row] == list(
                map(int, wire.keys[start : start + count])
            )
            start += count
        assert start == len(batch)
    else:
        # The fallback also balances this RPC independently; it only promises equal shards.
        assert sorted(wire.keys) == sorted(batch.keys)
        assert _PLAN_FIELDS.isdisjoint(wire.extra_info)
    expected_windows = expected_windows or [list(map(int, batch.keys))]
    engines = group.engines
    for engine in engines:
        assert len(engine.windows) == len(expected_windows)
        for marker, cells in engine.windows:
            assert marker is marked
            assert cells and all(cells)
            if rows is not None:
                assert len(cells) == rows
    for r in range(0, len(engines), 2):
        for i, expected in enumerate(expected_windows):
            cells = [engines[d].windows[i][1] for d in (r, r + 1)]
            assert sorted(key for rank in cells for row in rank for key in row) == sorted(expected)
            if r:
                # All physical PP stages of a logical DP rank receive the same cells in execution order.
                assert cells == [engines[d].windows[i][1] for d in (0, 1)]


@pytest.mark.parametrize(
    "actor_dynamic,ref_dynamic,colocated", [(True, True, False), (False, True, True), (True, False, True)]
)
def test_non_lora_ref_uses_its_registered_mesh_and_spec(cluster, actor_dynamic, ref_dynamic, colocated):
    trainer, batch = cluster(actor_dynamic=actor_dynamic, ref_dynamic=ref_dynamic, colocated=colocated)
    _run(trainer._compute_ref_log_prob, batch)
    _check(trainer.ref_policy_wg, batch, name="compute_ref_log_prob", marked=ref_dynamic, rows=8)
    assert "ref" in trainer.ref_policy_wg._dispatch_info
    assert all(not w.actor.engine.windows for w in trainer.actor_rollout_wg._workers)

    _run(trainer._compute_old_log_prob, batch)
    _check(
        trainer.actor_rollout_wg, batch, name="compute_log_prob", marked=actor_dynamic, rows=2 if actor_dynamic else 8
    )


def test_lora_ref_uses_actor_inference_not_ref_or_actor_training_cap(cluster):
    trainer, batch = cluster(lora=True, ref_dynamic=False)
    _run(trainer._compute_ref_log_prob, batch)
    group = trainer.actor_rollout_wg
    _check(group, batch, name="compute_log_prob", marked=True, rows=2)
    assert all(engine.disable_adapter_calls == 1 for engine in group.engines)
    assert set(group._dispatch_info) == {"actor"}


def _windows(batch, size):
    ids = list(map(int, batch.keys))
    return [ids[i : i + size] for i in range(0, len(ids), size)]


@pytest.mark.parametrize("scheduled", [True, False], ids=["scheduled", "fallback"])
def test_pp4_divisor4_reaches_every_stage_in_infer_and_update(cluster, monkeypatch, scheduled):
    # Both infer and update need >=5 rows before rounding (40 samples at cap 16; 20/window at cap 8); divisor=4 -> 8.
    trainer, batch = cluster(pp=4, seq_lens=(4,) * 40)
    if not scheduled:
        monkeypatch.setattr(trainer, "_get_packing_spec", lambda *args, **kwargs: None)
    group = trainer.actor_rollout_wg
    _run(trainer._compute_old_log_prob, batch)
    _check(group, batch, name="compute_log_prob", marked=scheduled, rows=8)
    for engine in group.engines:
        engine.windows.clear()
    windows = _windows(batch, 20)
    _run(trainer._update_actor, batch)
    _check(group, batch, name="update_actor", marked=scheduled, rows=8, expected_windows=windows)


@pytest.mark.parametrize("delta", [{"max_token_len": 32}, {"num_batches_divided_by": 2}])
def test_mismatched_forward_spec_never_partially_schedules(cluster, monkeypatch, delta):
    trainer, batch = cluster(pp=4, seq_lens=(4,) * 24)
    group = trainer.actor_rollout_wg
    worker = group._workers[-1]  # Same dp_rank as an earlier worker, but not an MP source.
    info = worker._query_dispatch_info("actor")
    replacement = replace(info, fwd_packing_spec=replace(info.fwd_packing_spec, **delta))
    monkeypatch.setattr(worker, "_query_dispatch_info", lambda mesh: replacement)
    _run(trainer._compute_old_log_prob, batch)
    _check(group, batch, name="compute_log_prob", marked=False, rows=4)
    for engine in group.engines:
        engine.windows.clear()
    windows = _windows(batch, 12)
    _run(trainer._update_actor, batch)
    _check(group, batch, name="update_actor", marked=True, rows=4, expected_windows=windows)


@pytest.mark.parametrize("damage", ["unequal_rows", "over_cap"])
def test_bad_second_window_falls_back_before_any_rank_executes(cluster, monkeypatch, damage):
    trainer, batch = cluster()
    windows = _windows(batch, 8)
    plan = trainer_base.plan_microbatch_pack
    calls = []

    def corrupt(*args, **kwargs):
        result = plan(*args, **kwargs)
        calls.append(result)
        if len(calls) == 2:
            left, right = result.cells
            if damage == "unequal_rows":
                right.append([right[0].pop()])
            else:
                left[0].append(right[0].pop())  # Three 4-token samples exceed cap=8.
        return result

    monkeypatch.setattr(trainer_base, "plan_microbatch_pack", corrupt)
    _run(trainer._update_actor, batch)
    assert len(calls) == 2
    _check(trainer.actor_rollout_wg, batch, name="update_actor", marked=False, rows=2, expected_windows=windows)


def test_force_group_size_keeps_original_pairs_at_worker_prepare(cluster):
    trainer, batch = cluster(seq_lens=(7, 1, 2, 6) * 4)
    batch.extra_info["force_group_size"] = 2
    _run(trainer._compute_old_log_prob, batch)
    group = trainer.actor_rollout_wg
    # Batch-level force_group_size falls back uniformly so original pairs remain intact.
    _check(group, batch, name="compute_log_prob", marked=False, rows=None)
    for engine in group.engines:
        for row in engine.windows[0][1]:
            assert len(row) % 2 == 0
            assert all(i % 2 == 0 and j == i + 1 for i, j in zip(row[::2], row[1::2], strict=True))


def test_critic_values_and_update_prepack_with_isolated_extra_info(cluster):
    # Actor uses mini_batch_size=8 (2 windows) while critic uses mini_batch_size=4 (4 windows).
    trainer, batch = cluster(use_critic=True, critic_mini_batch_size=4)
    _run(trainer._compute_values, batch)
    assert batch.extra_info == {}
    _check(trainer.critic_wg, batch, name="infer_batch", marked=True, rows=4)
    for engine in trainer.critic_wg.engines:
        engine.windows.clear()

    extra_before_critic = deepcopy(batch.extra_info)
    critic_windows = _windows(batch, 4)
    actor_windows = _windows(batch, 8)

    _run(trainer._update_critic, batch)
    assert batch.extra_info == extra_before_critic
    _check(trainer.critic_wg, batch, name="train_mini_batch", marked=True, rows=2, expected_windows=critic_windows)

    _run(trainer._update_actor, batch)
    assert batch.extra_info == extra_before_critic
    _check(trainer.actor_rollout_wg, batch, name="update_actor", marked=True, rows=2, expected_windows=actor_windows)


def test_ragged_actor_windows_do_not_need_dp_divisibility(cluster, monkeypatch):
    trainer, batch = cluster(seq_lens=(4,) * 10)
    # Each 5-trajectory optimizer window requires uneven non-empty shards on DP=2.
    monkeypatch.setattr(trainer_base, "get_window_balanced_partitions", lambda *args: pytest.fail("unexpected KK"))
    _run(trainer._update_actor, batch)
    group = trainer.actor_rollout_wg
    _check(group, batch, name="update_actor", marked=True, rows=2, expected_windows=_windows(batch, 5))
    assert group.rpc[1].extra_info["global_mini_batch_padding_counts"] == [0, 0]
