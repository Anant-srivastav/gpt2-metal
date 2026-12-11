"""
One Python function per kernel: works out the grid size and binds the arguments.

These only RECORD a launch. Nothing runs until gpu.end(), so a whole forward pass goes to
the GPU as one batch. Buffers are passed as (Buffer, byte offset) so that a kernel can work
on a slice of a bigger buffer, such as some rows of a matrix.
"""

import numpy as np

F32 = 4
MAX_M = 8                    # matmul kernels exist for 1..8 rows
MATMUL_SIMDGROUPS = 8        # simdgroups per threadgroup; each computes ROWS = 4 outputs
ATTENTION_THREADS = 256


def _at(buf, offset=0):
    return (buf, offset) if not isinstance(buf, tuple) else (buf[0], buf[1] + offset)


def matmul(gpu, x, w, b, y, M, K, N, mode=0):
    """
    y[M, N] (=, gelu=, +=) x[M, K] @ w[N, K].T + b.   mode: 0 set, 1 gelu, 2 add.
    More than 8 rows are done 8 at a time, which reads the weights once per group of 8.
    """
    if K % 4:
        raise ValueError("K must be a multiple of 4 (the kernel loads 4 floats at a time)")
    outputs_per_group = MATMUL_SIMDGROUPS * 4
    groups = -(-N // outputs_per_group)
    for start in range(0, M, MAX_M):
        m = min(MAX_M, M - start)
        gpu.launch(f"matmul_{m}", (groups, 1, 1), (32 * MATMUL_SIMDGROUPS, 1, 1),
                   [_at(x, start * K * F32), w, b, _at(y, start * N * F32),
                    np.int32(K), np.int32(N), np.int32(mode)])


def layer_norm(gpu, x, g, b, y, rows, C):
    gpu.launch("layer_norm", (rows, 1, 1), (32, 1, 1), [x, g, b, y, np.int32(C)])


def embed(gpu, ids, wte, wpe, x, M, C, pos0):
    gpu.launch("embed", (-(-C // 256), M, 1), (256, 1, 1),
               [ids, wte, wpe, x, np.int32(C), np.int32(pos0)])


def kv_write(gpu, qkv, kc, vc, M, C, D, pos0, t_max):
    gpu.launch("kv_write", (-(-C // 256), M, 1), (256, 1, 1),
               [qkv, kc, vc, np.int32(C), np.int32(D), np.int32(pos0), np.int32(t_max)])


def attention(gpu, qkv, kc, vc, out, M, C, D, pos0, t_max):
    if ATTENTION_THREADS % D:
        raise ValueError("head size must divide the attention threadgroup size")
    shared = (t_max + 32 + ATTENTION_THREADS) * F32
    gpu.launch("attention", (C // D, M, 1), (ATTENTION_THREADS, 1, 1),
               [qkv, kc, vc, out, np.int32(C), np.int32(D), np.int32(pos0), np.int32(t_max)],
               threadgroup_memory=shared)
