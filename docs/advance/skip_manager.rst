SkipManager: Cache and Replay Rollouts
=====================================

Last updated: 12/04/2026.

``skip.rollout_tq`` caches sampled training trajectories from TransferQueue and replays
them in place of regular training-batch generation. It is integrated into all V1 trainer modes: ``sync``,
``colocate_async``, and ``separate_async``.

Configuration
-------------

.. code-block:: yaml

   skip:
     rollout_tq:
       enable: true
       dump_dir: /path/to/rollout_dump
       steps: [1, 2, 3]
       action: cache
       load_mode: dump

* ``enable``: enable caching and replay. The default is ``false``.
* ``dump_dir``: root directory for cached trajectories.
* ``steps``: trainer ``global_steps`` at which caching or replay is active.
  An empty list disables caching and replay for all steps.
* ``action``: ``cache`` or ``repeat``.
* ``load_mode``: ``dump`` (default) or ``config``. This controls how the selected
  cache is matched to the current rollout request.

With ``cache``, a complete cache for the exact step is replayed. Otherwise,
normal rollout runs and the sampled training trajectories are saved.

With ``repeat``, the exact step is preferred, followed by the latest complete
cached step before it, then the earliest complete cached step after it. If no
complete cache exists, normal rollout runs and saves the result.

For example, append these overrides to a V1 training command:

.. code-block:: bash

   skip.rollout_tq.enable=True \
   skip.rollout_tq.dump_dir=/shared/rollout_cache \
   'skip.rollout_tq.steps=[1,2,3]' \
   skip.rollout_tq.action=cache

Run once to populate the cache, then rerun with the same cache settings to replay
those steps. Replayed trajectories are not a new policy
rollout and are intended for debugging and profiling.

StreamingDataloader integration
-------------------------------

The ``StreamingDataloader`` actor owns both the train dataloader and TransferQueue sampling,
so ``@SkipManager.annotate_tq(role="rollout_tq", phase="sample")`` attaches directly to
``StreamingDataloader.sample``:

* **Cache miss**: the actor performs normal rollout sampling and persists the returned
  trajectory fields, tags, and keys. Validation partitions are not saved.
* **Cache hit**: the actor advances its train dataloader to keep checkpoint state aligned,
  maps one cached inner batch to fresh prompt UIDs, writes those trajectory fields into
  TransferQueue, and returns that exact ``KVBatchMeta`` without invoking normal sampling.

Step constraints:

* ``sync`` supports arbitrary configured steps such as ``[1, 3, 5]``; each step
  independently captures or replays its cache.
* ``colocate_async`` and ``separate_async`` require configured steps to be a contiguous
  prefix from the current training start (e.g., ``[1, 2, 3]`` for a fresh run). Streaming
  prefetch does not preserve a reliable mapping between dispatch step and training step,
  so sparse async cache steps are rejected.
* An async prefix must be either fully cached (replay run) or entirely uncached (capture
  run). Partial caches and gaps fail closed. Async replay also requires an empty train
  TransferQueue at startup; during replay, watermark refill stays paused for the cached
  prefix and starts on the first normal step after the prefix.

Cache layout
------------

.. code-block:: text

   <dump_dir>/
     <experiment_name>_<project_name>/
       GBS<gen_batch_size>_N<n>_in<max_prompt_length>_out<max_response_length>/
         <global_step>/
           0/
             tq_batch.pt
             meta.json
           1/
             tq_batch.pt
             meta.json
           ...

``gen_batch_size`` falls back to ``data.train_batch_size`` when unset.
``n`` is ``actor_rollout_ref.rollout.n``.

The number of inner directories equals
``trainer.v1.<trainer_mode>.parameter_sync_step``, defaulting to one when unset
(as in sync and colocated async). Each sample call writes or reads one numbered
inner directory. A cache is considered complete when every required inner
directory contains both files; this check does not validate their contents.

``tq_batch.pt`` stores trajectory tensors, keys, tags, and the saved step.
``meta.json`` records the step and trajectory count. Keep the model, data schema,
and cache settings compatible when reusing a cache; the directory name does not
encode all training settings.

Replay behavior
---------------

In ``dump`` mode, replay loads one inner batch per ``sample`` call, groups trajectories by their
original prompt UID (``tq_schema.uid_of(key)``), and maps those groups onto the
fresh prompt UIDs. If fewer groups or responses are cached than requested, they
are reused cyclically; excess groups are omitted. ``global_steps`` is updated to
the current trainer step, and cached ``min_global_steps`` / ``max_global_steps``
tags are shifted by the offset between the current trainer step and the loaded
cache step. Trajectory fields are written to TransferQueue and the exact
``KVBatchMeta`` is returned directly without adding prompt-level markers.

With ``skip.rollout_tq.load_mode=config``, the cache must have one group for each
prompt in the current submission and all session IDs from 0 to ``rollout.n - 1``
in each group. A session can produce several trajectory rows. For example, when
``rollout.n=2``, keys ending in ``0_0``, ``0_1``, and ``1_0`` cover both sessions.
Replay retains all three rows and their original session and output indices.
Each streaming sample checks its selected inner batch before writing trajectories.
A hit preserves their saved tensor layout and returns their keys and shifted tags directly.
On a layout mismatch, or a different per-prompt session count, the actor uses the
prompts it already read for live sampling. Async actors end the replay prefix at
the first mismatch so watermark refill can resume. Normal live-rollout limits
still apply, including the fixed session count required by async trainers.
The selected dump stays on disk.

Implementation
--------------

* ``verl/trainer/utils/skip/config.py`` defines ``RolloutTqSkipConfig`` and ``SkipManagerConfig``.
* ``verl/trainer/utils/skip/skip_manager.py`` manages step state and the ``annotate_tq`` decorator.
* ``verl/trainer/utils/skip/rollout_skip.py`` implements cache validation, storage, selection, and injection.
* ``verl/trainer/ppo/v1/streaming_dataloader.py`` and ``trainer_separate_async.py`` provide the integration points.

The old V0 and fully async recipe skip implementations remain available in their
pinned verl v0.9.1 dependency.
