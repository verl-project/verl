# Native HCCL weight transfer

This directory is reserved for vLLM-Ascend's `hccl` trainer and worker tests. No HCCL case is enabled yet.

HCCL needs a trainer device separate from the rollout ranks. Reuse the [model fixtures](../models/), [checkpoint stream](../checkpoint.py) and [cold-load reference](../reference.py). Keep communicator initialization, rank offsets, broadcast and shutdown in this directory. The colocated IPC runner assumes one trainer per rollout device and exchanges device handles.

The existing [verl HCCL checkpoint tests](../../../../../checkpoint_engine/test_correctness_on_npu.py) exercise a different transport.
