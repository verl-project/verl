# Copyright 2026 verl contributors
# Licensed under the Apache License, Version 2.0.
"""The memory-release patch preserves MCore's recomputation context."""

import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class RecomputationContextTest(unittest.TestCase):
    def setUp(self):
        import megatron.core.tensor_parallel.random as rd

        from verl.workers.engine.megatron.patch.mcore_patch import apply_patch_megatron_recomputation_backward

        self.rd = rd
        self.original_backward = rd.CheckpointFunction.__dict__["backward"]
        self.original_state = rd.is_checkpointing()
        apply_patch_megatron_recomputation_backward()

    def tearDown(self):
        self.rd.CheckpointFunction.backward = self.original_backward
        if self.original_state:
            self.rd._set_checkpointing()
        else:
            self.rd._unset_checkpointing()

    def exercise(self, fail, previous_state):
        calls = []
        value = torch.arange(16, dtype=torch.float32, device="cuda", requires_grad=True)
        expected = value.detach().clone() * 2

        def forward(tensor):
            calls.append(self.rd.is_checkpointing())
            self.assertTrue(self.rd.is_checkpointing())
            if fail and len(calls) == 2:
                raise RuntimeError("intentional recompute failure")
            return tensor.square()

        output = self.rd.checkpoint(forward, False, value)
        if previous_state:
            self.rd._set_checkpointing()
        else:
            self.rd._unset_checkpointing()
        if fail:
            with self.assertRaisesRegex(RuntimeError, "intentional recompute failure"):
                output.sum().backward()
        else:
            output.sum().backward()
            self.assertTrue(torch.equal(value.grad, expected))
        self.assertEqual(calls, [True, True])
        self.assertEqual(self.rd.is_checkpointing(), previous_state)

    def test_gradient_and_outer_context(self):
        for previous_state in (False, True):
            with self.subTest(previous_state=previous_state):
                self.exercise(False, previous_state)

    def test_exception_restores_outer_context(self):
        for previous_state in (False, True):
            with self.subTest(previous_state=previous_state):
                self.exercise(True, previous_state)
