"""
Matmul kernel benchmark: GPU time and achieved memory bandwidth, by number of rows.

    python3 bench_kernels.py

For each GPT-2 medium weight shape, multiplies M = 1..8 rows by the weight matrix 30 times
and reports the fastest GPU time (from the GPU's own timestamps, so CPU load does not count;
other GPU work can only slow a run down, so the fastest run is the least disturbed).
Bandwidth = bytes of weights read / GPU time: the weights dominate memory traffic.

The kernel is meant to make M = 8 cost about the same as M = 1. That is what speculative
decoding needs: checking 8 guessed tokens should cost about as much as generating one.
"""

import json
import os
import sys

import numpy as np

from metal import ops
from metal.runtime import GPU

ROOT = os.path.dirname(os.path.abspath(__file__))
SHAPES = {"attention qkv": (1024, 3072), "attention out": (1024, 1024),
          "mlp up": (1024, 4096), "mlp down": (4096, 1024), "output layer": (1024, 50257)}
REPEATS = 30
LAYERS = 24        # matmuls per timing: one per layer, on separate weights, like a real pass


def time_matmul(gpu, K, N, M):
    """Fastest GPU seconds for one K x N matmul with M rows, averaged over LAYERS weights."""
    rng = np.random.default_rng(0)
    n_w = 1 if N > 10000 else LAYERS          # the output layer exists once
    ws = [gpu.upload(rng.standard_normal((N, K), dtype=np.float32)) for _ in range(n_w)]
    b, x, y = gpu.upload(np.zeros(N, np.float32)), gpu.upload(np.ones((8, K), np.float32)), gpu.buffer(8 * N * 4)
    times = []
    for _ in range(REPEATS):
        gpu.begin()
        for w in ws:
            ops.matmul(gpu, x, w, b, y, M, K, N)
        times.append(gpu.end() / n_w)
    return min(times)


def main():
    gpu = GPU(sys.argv[1]) if len(sys.argv) > 1 else GPU()
    print(f"{gpu.name}\n")
    results = {}
    for name, (K, N) in SHAPES.items():
        row = [time_matmul(gpu, K, N, M) for M in range(1, 9)]
        results[name] = {"K": K, "N": N, "us": [round(t * 1e6, 1) for t in row],
                         "GBps_M1": round(K * N * 4 / row[0] / 1e9, 1)}
        print(f"{name:<14} {K}x{N:<6} " + " ".join(f"{t * 1e6:7.1f}" for t in row)
              + f"  us for M=1..8   {results[name]['GBps_M1']:6.1f} GB/s at M=1   "
              f"M=8 costs {row[7] / row[0]:4.2f}x M=1")
    with open(os.path.join(ROOT, "assets", "bench_kernels.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
