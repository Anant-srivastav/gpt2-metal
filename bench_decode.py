"""
Plain decoding speed: my Metal kernels vs NumPy on the CPU vs PyTorch on the GPU (MPS).

    python3 bench_decode.py

Greedy, 3 prompts x 64 new tokens, for GPT-2 small and medium, after a warm-up; the fastest
of 3 runs is reported for every engine. All three
use the same weights file. PyTorch (needs torch and transformers) runs Hugging Face's GPT-2
with its key/value cache on the Apple GPU: a reference for what optimized kernels achieve.
Checks that my GPU output equals the NumPy output token for token.

The NumPy copy of the weights is freed once the GPU copy exists, and the GPU copy before
PyTorch's is built, so at most two copies are in memory at once. On a Mac the GPU uses the
same RAM as the CPU, so three copies of GPT-2 medium would need over 4 GB.
"""

import gc
import json
import os
import time

import numpy as np

from gpt2.generate import generate
from gpt2.weights import load_gpt2, load_safetensors
from metal.gpt2_gpu import GPUGPT2
from metal.runtime import GPU

ROOT = os.path.dirname(os.path.abspath(__file__))
N_NEW = 64
PROMPTS = ["Alan Turing theorized that computers would one day become",
           "The history of the Roman Empire begins with",
           "def binary_search(arr, target):\n"]
MODELS = {"gpt2": (12, 768, 12), "gpt2-medium": (24, 1024, 16)}    # layers, n_embd, heads


def timed(fn, prompts_ids, repeats=3):
    """Outputs and the FASTEST of `repeats` runs' tokens/s: other programs can only slow a run down."""
    fn(prompts_ids[0][:4])                                  # warm-up
    best = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        outs = [fn(ids) for ids in prompts_ids]
        best = max(best, len(prompts_ids) * N_NEW / (time.perf_counter() - start))
    return outs, best


def metal_runner(gpu, params, n_head):
    model = GPUGPT2(gpu, params, n_head)

    def run(ids):
        model.reset()
        seq = list(ids)
        for _ in range(N_NEW):
            seq.append(int(np.argmax(model.logits(seq))))
        return seq[len(ids):]
    return run


def torch_runner(name):
    try:
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError:
        return None
    n_layer, n_embd, n_head = MODELS[name]
    model = GPT2LMHeadModel(GPT2Config(n_layer=n_layer, n_embd=n_embd, n_head=n_head))
    tensors = load_safetensors(os.path.join(ROOT, "weights", name, "model.safetensors"))
    state = {k: torch.from_numpy(v) for k, v in tensors.items() if not k.endswith(".attn.bias")}
    model.transformer.load_state_dict(state, strict=False)
    model.tie_weights()
    model = model.to("mps").eval()

    @torch.no_grad()
    def run(ids):
        x = torch.tensor([ids], device="mps")
        out = model.generate(x, max_new_tokens=N_NEW, min_new_tokens=N_NEW, do_sample=False,
                             pad_token_id=50256)
        return out[0, len(ids):].tolist()
    return run


def main():
    gpu = GPU()
    results = {}
    for name in MODELS:
        tok, params = load_gpt2(os.path.join(ROOT, "weights", name))
        n_head = MODELS[name][2]
        ids = [tok.encode(p) for p in PROMPTS]
        cpu_out, cpu_tps = timed(lambda i: generate(i, params, n_head, N_NEW, use_cache=True), ids)
        run = metal_runner(gpu, params, n_head)
        del params                                          # the GPU has its own copy now
        gc.collect()
        gpu_out, gpu_tps = timed(run, ids)
        del run
        gc.collect()
        row = {"numpy_cpu": round(cpu_tps, 1), "metal_gpu": round(gpu_tps, 1),
               "identical_to_numpy": gpu_out == cpu_out}
        torch_run = torch_runner(name)
        if torch_run:
            torch_out, torch_tps = timed(torch_run, ids)
            row["pytorch_mps"] = round(torch_tps, 1)
            row["pytorch_same_tokens"] = torch_out == cpu_out
            del torch_run
            gc.collect()
        results[name] = row
        print(f"{name:<12} NumPy CPU {cpu_tps:6.1f} tok/s   my Metal kernels {gpu_tps:6.1f} tok/s   "
              + (f"PyTorch MPS {row['pytorch_mps']:6.1f} tok/s   " if "pytorch_mps" in row else "")
              + f"identical to NumPy: {row['identical_to_numpy']}")
    with open(os.path.join(ROOT, "assets", "bench_decode.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
