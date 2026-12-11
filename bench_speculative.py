"""
Speculative decoding on the GPU: GPT-2 small drafts, GPT-2 medium checks.

    python3 bench_speculative.py

1. Cost of one GPT-2 medium pass by number of new tokens (wall clock and GPU time).
2. GPT-2 medium alone vs speculative decoding for k = 1..8 guesses per round: 6 prompts
   x 128 tokens, greedy. The output must be identical to GPT-2 medium alone; this is checked.
3. The same with sampling at temperature 0.8, at the best k.

Every speed is the FASTEST of 5 runs, and every pass cost the fastest of 15. Other programs
on the machine can only slow a run down, never speed it up, so the fastest run is the one
least disturbed (the same reasoning as Python's timeit). The baseline is measured the same
way, so the comparison stays fair.

If ../llm-serving-engine/assets/bench_speculative.json exists (the same benchmark with
NumPy on the CPU), the chart puts both side by side.
"""

import gc
import json
import os
import time

import numpy as np

from gpt2.weights import load_gpt2
from metal.gpt2_gpu import GPUGPT2
from metal.runtime import GPU
from speculative import speculative_generate

ROOT = os.path.dirname(os.path.abspath(__file__))
CPU_RESULTS = os.path.join(ROOT, "..", "llm-serving-engine", "assets", "bench_speculative.json")
N_NEW = 128
PROMPTS = [
    "Alan Turing theorized that computers would one day become",
    "The history of the Roman Empire begins with",
    "def binary_search(arr, target):\n",
    "Here is a list of the ten largest cities in the United States:\n1.",
    "Once upon a time, in a small village at the edge of a forest,",
    "The mitochondria is the powerhouse of the cell. It produces",
]
PASS_TOKENS = (1, 2, 3, 5, 7, 9)


def gpu_model(gpu, name, n_head):
    """Loads a model onto the GPU and frees the NumPy copy, to keep memory use low."""
    tok, params = load_gpt2(os.path.join(ROOT, "weights", name))
    model = GPUGPT2(gpu, params, n_head)
    del params
    gc.collect()
    return tok, model


def pass_cost(model, ids, n_tokens, repeats=15):
    """Fastest (wall ms, GPU ms) of one pass over n_tokens new tokens after len(ids) cached."""
    model.reset()
    model.logits(ids)
    wall, busy = [], []
    for _ in range(repeats):
        model.rollback(len(ids))
        start = time.perf_counter()
        model.logits(ids + [11] * n_tokens, all_logits=True)
        wall.append(time.perf_counter() - start)
        busy.append(model.last_gpu_seconds)
    return round(min(wall) * 1e3, 2), round(min(busy) * 1e3, 2)


def run(prompts_ids, target, draft, k, temperature=0.0, seed=0, repeats=5):
    """The fastest of `repeats` runs. Outputs and acceptance are the same in every run."""
    runs = [run_once(prompts_ids, target, draft, k, temperature, seed) for _ in range(repeats)]
    return max(runs, key=lambda r: r[1])


def run_once(prompts_ids, target, draft, k, temperature, seed):
    rng = np.random.default_rng(seed)
    outs, totals = [], {"proposed": 0, "accepted": 0, "rounds": 0}
    start = time.perf_counter()
    for ids in prompts_ids:
        out, stats = speculative_generate(ids, target, draft, N_NEW, k=k,
                                          temperature=temperature, rng=rng)
        outs.append(out)
        for key in totals:
            totals[key] += stats[key]
    return outs, sum(len(o) for o in outs) / (time.perf_counter() - start), totals


def main():
    gpu = GPU()
    tok, draft = gpu_model(gpu, "gpt2", 12)
    _, target = gpu_model(gpu, "gpt2-medium", 16)
    prompts_ids = [tok.encode(p) for p in PROMPTS]
    run(prompts_ids[:2], target, draft, 4, repeats=1)       # warm-up

    costs = {t: pass_cost(target, prompts_ids[1] * 3, t) for t in PASS_TOKENS}
    print("One GPT-2 medium pass on the GPU, by new tokens (wall ms / GPU ms):")
    print("  " + "   ".join(f"{t} -> {w:.1f} / {g:.1f}" for t, (w, g) in costs.items()) + "\n")

    _, draft_tps, _ = run(prompts_ids, draft, None, 0)
    base_outs, base_tps, _ = run(prompts_ids, target, None, 0)
    print(f"GPT-2 small alone:   {draft_tps:6.1f} tok/s")
    print(f"GPT-2 medium alone:  {base_tps:6.1f} tok/s   (baseline)\n")

    rows = []
    print("Greedy:")
    for k in (1, 2, 3, 4, 5, 6, 8):
        outs, tps, st = run(prompts_ids, target, draft, k)
        same = outs == base_outs
        rows.append({"k": k, "tokens_per_s": round(tps, 1), "speedup": round(tps / base_tps, 2),
                     "acceptance": round(st["accepted"] / st["proposed"], 3),
                     "tokens_per_target_pass": round(sum(len(o) for o in outs) / st["rounds"], 2),
                     "identical_to_baseline": same})
        r = rows[-1]
        print(f"  k={k}: {tps:6.1f} tok/s  {r['speedup']:4.2f}x   accepted {r['acceptance']:5.1%}   "
              f"{r['tokens_per_target_pass']:4.2f} tokens per target pass   identical output: {same}")
        if not same:
            raise SystemExit("greedy speculative output differs from the target alone: a bug")

    best = max(rows, key=lambda r: r["tokens_per_s"])["k"]
    _, s_base, _ = run(prompts_ids, target, None, 0, temperature=0.8)
    _, s_tps, s_st = run(prompts_ids, target, draft, best, temperature=0.8)
    sampled = {"k": best, "temperature": 0.8, "baseline_tokens_per_s": round(s_base, 1),
               "tokens_per_s": round(s_tps, 1), "speedup": round(s_tps / s_base, 2),
               "acceptance": round(s_st["accepted"] / s_st["proposed"], 3)}
    print(f"\nSampling, temperature 0.8, k={best}: {s_tps:6.1f} tok/s vs {s_base:6.1f}  "
          f"{sampled['speedup']:4.2f}x   accepted {sampled['acceptance']:5.1%}")

    result = {"draft_alone_tokens_per_s": round(draft_tps, 1),
              "target_alone_tokens_per_s": round(base_tps, 1),
              "target_pass_ms_by_new_tokens": {t: {"wall": w, "gpu": g} for t, (w, g) in costs.items()},
              "greedy": rows, "sampled": sampled}
    with open(os.path.join(ROOT, "assets", "bench_speculative.json"), "w") as f:
        json.dump(result, f, indent=1)
    plot(result)


def plot(gpu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cpu = None
    if os.path.exists(CPU_RESULTS):
        with open(CPU_RESULTS) as f:
            cpu = json.load(f)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    ts = list(PASS_TOKENS)
    g_cost = [gpu["target_pass_ms_by_new_tokens"][t]["wall"] for t in ts]
    if cpu:
        c_cost = [cpu["target_pass_ms_by_new_tokens"][str(t)] for t in ts]
        a.plot(ts, [c / c_cost[0] for c in c_cost], "o-", color="#9aa5b1", label="NumPy, CPU")
    a.plot(ts, [g / g_cost[0] for g in g_cost], "o-", color="#3b7dd8", label="my Metal kernels, GPU")
    a.set_xlabel("new tokens in one GPT-2 medium pass")
    a.set_ylabel("cost relative to a 1-token pass")
    a.set_title("Checking k guesses should cost about one token")
    a.set_ylim(0, None)
    a.legend()
    a.grid(alpha=0.3)

    if cpu:
        b.plot([r["k"] for r in cpu["greedy"]], [r["speedup"] for r in cpu["greedy"]], "o-",
               color="#9aa5b1", label="NumPy, CPU")
    b.plot([r["k"] for r in gpu["greedy"]], [r["speedup"] for r in gpu["greedy"]], "o-",
           color="#3b7dd8", label="my Metal kernels, GPU")
    b.axhline(1.0, color="#e0a458", ls="--", lw=1)
    b.set_xlabel("guesses per round (k)")
    b.set_ylabel("speed-up over GPT-2 medium alone")
    b.set_title("Speculative decoding, greedy, same algorithm")
    b.legend()
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "assets", "speculative.png"), dpi=130)


if __name__ == "__main__":
    main()
