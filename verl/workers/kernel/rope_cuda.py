# Copyright 2026 Individual Contributor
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
"""BF16 split-half RoPE for packed [1, token, head, channel] tensors."""

import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[4, 5])
def rotary_qk(q_heads: int, k_heads: int, dim: int, backward: bool):
    tokens = T.dynamic("tokens")
    half = dim // 2
    threads = 128
    heads = q_heads + k_heads

    @T.macro
    def rotate(src, dst, cos, sin, t, h, i):
        # Match eager BF16 rounding after *each* product, including in the adjoint.
        j = i + half
        a = src[0, t, h, i]
        b = src[0, t, h, j]
        u = T.ieee_mul(a, cos[0, t, i])
        v = T.ieee_mul(b, cos[0, t, j])
        if backward:
            dst[0, t, h, i] = T.ieee_add(u, T.ieee_mul(b, sin[0, t, j]))
            dst[0, t, h, j] = T.ieee_sub(v, T.ieee_mul(a, sin[0, t, i]))
        else:
            dst[0, t, h, i] = T.ieee_sub(u, T.ieee_mul(b, sin[0, t, i]))
            dst[0, t, h, j] = T.ieee_add(v, T.ieee_mul(a, sin[0, t, j]))

    @T.prim_func
    def kernel(
        q: T.Tensor([1, tokens, q_heads, dim], T.bfloat16),
        k: T.Tensor([1, tokens, k_heads, dim], T.bfloat16),
        cos: T.Tensor([1, tokens, dim], T.bfloat16),
        sin: T.Tensor([1, tokens, dim], T.bfloat16),
        q_out: T.Tensor([1, tokens, q_heads, dim], T.bfloat16),
        k_out: T.Tensor([1, tokens, k_heads, dim], T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(tokens * heads * half, threads), threads=threads) as bx:
            index = bx * threads + T.get_thread_binding()
            t = index // (heads * half)
            h = index // half % heads
            i = index % half
            if t < tokens:
                if h < q_heads:
                    rotate(q, q_out, cos, sin, t, h, i)
                else:
                    rotate(k, k_out, cos, sin, t, h - q_heads, i)

    return kernel
