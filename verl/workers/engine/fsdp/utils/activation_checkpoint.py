# Copyright 2026 Individual Contributor: ccuuy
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


def enable_gradient_checkpointing(model, interval: int = 1) -> None:
    """Checkpoint every ``interval``-th Hugging Face block, starting with block zero.

    An interval of one preserves full non-reentrant checkpointing. Larger
    intervals trade activation memory for less backward recomputation and require
    the HF GradientCheckpointingLayer API. Layer order follows model.modules().
    """
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        raise ValueError("gradient_checkpointing_interval must be a positive integer")
    layers = []
    if interval > 1:
        from transformers.modeling_layers import GradientCheckpointingLayer

        layers = [module for module in model.modules() if isinstance(module, GradientCheckpointingLayer)]
        if not layers:
            raise ValueError("gradient_checkpointing_interval > 1 requires HF GradientCheckpointingLayer blocks")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = index % interval == 0
