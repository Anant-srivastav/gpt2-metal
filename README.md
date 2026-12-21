# GPT-2 on the Apple GPU, With Hand-Written Metal Kernels

GPT-2 running on the Apple M4 Pro GPU through GPU kernels I wrote myself in Metal Shading
Language, driven from Python through a ~100-line Objective-C runtime. No PyTorch, no MLX,
no Metal wrapper libraries.

**Write-up:** [Serving GPT-2 from scratch: continuous batching, and why speculative decoding needed a GPU kernel](https://huggingface.co/spaces/ANANT786/llm-serving-from-scratch) (Hugging Face).

The project picks up where my [LLM serving engine](https://github.com/Anant-srivastav/llm-serving-engine)
left off. There, speculative decoding (a small model guesses tokens, a big model checks
several at once) was correct but **slower** on the CPU: with NumPy, checking 7 tokens
cost 3.7x as much as generating one, and the technique only pays off if that ratio is
close to 1. Here I wrote a matrix-multiply kernel that reads every weight from memory
once no matter how many tokens it multiplies, so that checking several guesses costs
about the same as generating one.

## Results

Measured on an Apple M4 Pro (20-core GPU), float32 throughout. **Other heavy jobs (a 3B-model
run and a training run) were running on the same Mac during the final measurements.** To
limit their effect, every speed is the fastest of several runs: other programs can only slow
a run down, so the fastest run is the least disturbed. Absolute numbers on an idle machine
are higher. Every GPU comparison (and the decode table) was measured in one session under the
same conditions; the CPU columns come from the serving engine's earlier run.

### The core result: checking several tokens now costs about the same as one

One GPT-2 medium (355M) forward pass, by number of new tokens in it:

| New tokens | 1 | 2 | 3 | 5 | 7 | 9 |
|---|---|---|---|---|---|---|
| NumPy on the CPU (serving engine) | 15.3 ms | 53.5 ms | 54.9 ms | 54.7 ms | 56.5 ms | 57.2 ms |
| **My Metal kernels, GPU** | **8.7 ms** | **8.7 ms** | **9.0 ms** | **9.9 ms** | **10.4 ms** | 16.0 ms |
| GPU cost relative to 1 token | 1.00x | 1.00x | 1.03x | 1.14x | 1.20x | 1.84x |

On the CPU, 7 tokens cost 3.7x one token; on the GPU, 1.2x. (9 tokens costs more because
the matmul handles up to 8 rows at once, so 9 rows read the weights twice.)

### Speculative decoding: from slower to faster, same algorithm

GPT-2 small drafts k tokens, GPT-2 medium checks them. 6 prompts x 128 tokens, greedy;
output **identical** to GPT-2 medium alone at every k (checked). The CPU column is the same
benchmark from the serving engine.

| k | Guesses accepted | Tokens per GPT-2 medium pass | CPU (NumPy) | **GPU (my kernels)** |
|---|---|---|---|---|
| 1 | 87.5% | 1.87 | 0.44x | **1.22x** |
| 2 | 80.7% | 2.60 | 0.56x | **1.34x** |
| 3 | 72.3% | 3.15 | 0.64x | **1.27x** |
| 4 | 67.5% | 3.66 | 0.70x | **1.29x** |
| 6 | 59.6% | 4.49 | 0.73x | **1.14x** |
| 8 | 51.4% | 5.02 | 0.74x | 0.95x |

Speed-up over GPT-2 medium alone, measured the same way. The speed-ups are relative to GPT-2 medium
alone in the same loaded session (62.5 tok/s); absolute speeds in this run are depressed, so
compare ratios, not tok/s. In the three runs where k = 3 was not
stalled by other jobs, it measured between 1.27x and 1.47x. With sampling (temperature 0.8, k = 2): 1.19x, 67% of
guesses accepted. A simple model from the measured pass costs (k draft steps plus one
target pass, divided by tokens per pass) predicts about 1.3-1.5x at k = 3 (1.3x from this run's measured speeds, 1.5x using
GPU-only draft time), so the measured
values are in the expected range; the gap is the load from other jobs and Python overhead.

![Pass cost by tokens, CPU vs GPU, and speculative decoding speed-up by k](assets/speculative.png)

### Plain decoding: my kernels vs NumPy vs PyTorch

Greedy, 3 prompts x 64 tokens, fastest of 3 runs. All three produce **identical tokens**.

| Model | NumPy, CPU | **My Metal kernels** | PyTorch on the GPU (MPS) |
|---|---|---|---|
| GPT-2 small (124M) | 135.7 tokens/s | **175.9 tokens/s** | 128.6 tokens/s |
| GPT-2 medium (355M) | 56.7 tokens/s | **106.9 tokens/s** | 78.3 tokens/s |

Be careful with the PyTorch comparison: its number includes Hugging Face's `generate()` loop,
which does a lot of Python work per token, so it measures more than PyTorch's GPU kernels.
It shows this engine beats PyTorch + Hugging Face `generate()` end to end; it does not show
that these kernels beat PyTorch's MPS kernels.

### Matmul kernel: memory bandwidth and cost by row count

GPU time from the GPU's own timestamps, fastest of 30 runs, GPT-2 medium weight shapes.

| Weight | Size | Time, 1 row | Bandwidth, 1 row | 8 rows vs 1 row |
|---|---|---|---|---|
| attention qkv | 1024 x 3072 | 63 µs | 199 GB/s | 1.57x |
| attention out | 1024 x 1024 | 27 µs | 157 GB/s | 1.98x |
| MLP up | 1024 x 4096 | 76 µs | 222 GB/s | 1.28x |
| MLP down | 4096 x 1024 | 78 µs | 215 GB/s | 1.02x |
| output layer | 1024 x 50257 | 859 µs | 240 GB/s | 0.96x |

The large matrices reach 200-240 GB/s; Apple lists the M4 Pro's memory bandwidth as
273 GB/s. The small 1024 x 1024 matrix is the weak spot: it has too few outputs to keep
every GPU core busy, so extra rows show up in its time.

### Limits

- **Measured with other jobs running** (see above and [LOG.md](LOG.md), entry 4).
- **float32 only.** Half-precision weights would halve the memory traffic and roughly double decode speed.
- **One sequence at a time.** No batching of several users, unlike the serving engine.
- **Simple attention kernel.** Each thread loops over the head dimension; fine for GPT-2's
  1024-token context, not for long contexts (where FlashAttention-style tiling would matter).
- **Prefill is not optimized:** prompts go through the matmul 8 rows at a time.

## How it works

### The runtime: Python → Objective-C → GPU

[metal/runtime.m](metal/runtime.m) finds the GPU, compiles the kernel source at run time
(no Xcode needed), allocates buffers and launches kernels. Python calls it through `ctypes`
([metal/runtime.py](metal/runtime.py)).

- **No copies:** on Apple silicon the CPU and GPU share the same RAM. Buffers are allocated
  in shared memory, and NumPy reads and writes them directly through a pointer.
- **One submission per forward pass:** a GPT-2 medium pass is about 200 kernel launches.
  They are all recorded into one command buffer, submitted once and waited on once.

### The kernels ([metal/kernels.metal](metal/kernels.metal))

| Kernel | Work split | What it does |
|---|---|---|
| `matmul_1` .. `matmul_8` | one simdgroup (32 threads) per 4 outputs | `y = x @ w.T + b` for 1-8 token rows, optional GELU or residual add |
| `layer_norm` | one simdgroup per row | mean, then variance around it, then scale and shift |
| `attention` | one threadgroup per (head, token) | scores, softmax with threadgroup-wide max and sum, weighted sum of values |
| `kv_write` | one thread per value | copies new keys and values into the cache |
| `embed` | one thread per value | token embedding + position embedding |

**The matmul is the important one.** Generating text multiplies a handful of token vectors
by large weight matrices. That is limited by how fast the weights stream from memory, not
by arithmetic. So the kernel:

1. stores each weight matrix with one *output* per row, so the 32 threads of a simdgroup
   read one contiguous row together, 4 floats each per step (fully coalesced loads);
2. holds each loaded group of 4 weights in registers and multiplies it against **all**
   M token rows before loading the next, so the weights are read once for M rows;
3. takes M as a template parameter: the compiler unrolls the loops over rows and keeps
   every accumulator in a register; `matmul_1` .. `matmul_8` are compiled separately;
4. adds up the 32 partial sums of a simdgroup with `simd_sum`, a hardware reduction.

Fusing the bias, the GELU and the residual add into the matmul saves separate kernels
that would read and write the whole activation again.

### Speculative decoding

[speculative.py](speculative.py) reuses the serving engine's speculative decoding function unchanged
(only its paged-cache wrapper was removed): the draft
proposes k tokens, the target scores them all in one pass, and each guess is accepted with
probability `min(1, q/p)`, with rejected guesses replaced from `max(0, q - p)`. This makes
the output follow the target model's distribution exactly, and with greedy decoding it is
identical to running the target alone. The GPU model only had to offer the same three
methods: `logits(ids, all_logits)`, `rollback(n)` and `reset()`.

## How to run it

Needs an Apple silicon Mac and the Xcode Command Line Tools (for `clang`).

```bash
pip install numpy regex matplotlib
```

```bash
python3 scripts/download.py
```

```bash
python3 scripts/download.py gpt2-medium
```

```bash
python3 -m unittest discover -s tests -t . -v
```

```bash
python3 bench_kernels.py
```

```bash
python3 bench_speculative.py
```

```bash
python3 bench_decode.py
```

The runtime is compiled automatically into `metal/build/` on first use.
`bench_decode.py` also needs `torch` and `transformers` for the PyTorch comparison
(it skips it without them). Close other heavy programs before benchmarking (see
[LOG.md](LOG.md), entry 4).

## Code map

| File | Lines | What it does |
|---|---|---|
| [metal/runtime.m](metal/runtime.m) | ~100 | Objective-C: device, kernel compilation, shared buffers, command batches |
| [metal/runtime.py](metal/runtime.py) | ~110 | Builds and wraps the runtime for Python via ctypes |
| [metal/kernels.metal](metal/kernels.metal) | ~210 | The GPU kernels |
| [metal/ops.py](metal/ops.py) | ~40 | Grid sizes and argument binding, one function per kernel |
| [metal/gpt2_gpu.py](metal/gpt2_gpu.py) | ~90 | GPT-2 forward pass on the GPU, with a key/value cache that can roll back |
| [speculative.py](speculative.py) | ~110 | Speculative decoding, copied from the serving engine |
| [gpt2/](gpt2/) | | NumPy model, tokenizer and weight loader from the GPT-2 inference engine |
| [bench_kernels.py](bench_kernels.py) | | Matmul GPU time and memory bandwidth, by row count |
| [bench_speculative.py](bench_speculative.py) | | Pass cost, and speculative decoding speed and acceptance |
| [bench_decode.py](bench_decode.py) | | Decoding speed: NumPy CPU vs my kernels vs PyTorch MPS |

## Tests

22 tests. Each kernel is checked against the NumPy code it replaces on random inputs, the
whole model against NumPy on a tiny fake model and on the real GPT-2, and speculative
decoding for identical greedy output and the correct sampling distribution.

| Test | The mistake it catches |
|---|---|
| `test_every_row_count` | A matmul variant (`matmul_1` .. `matmul_8`) that mishandles its number of rows |
| `test_n_not_a_multiple_of_the_tile` | Writing outputs past the end of the matrix |
| `test_several_new_tokens_after_cache` | A wrong causal mask when several new tokens follow a long history (speculative decoding's case) |
| `test_more_keys_than_threads` | Attention that only works when every key has its own thread |
| `test_rollback_then_continue` | Keeping keys and values of rejected guesses after a rollback |
| `test_all_logits_for_more_rows_than_one_output_batch` | The crash in [LOG.md](LOG.md), entry 5 |
| `test_greedy_identical_to_medium_alone` | Any difference between speculative and plain decoding on the real models |

The kernel tests were checked by breaking the causal mask on purpose: 4 of 5 attention tests failed.

## What I learned

See [LOG.md](LOG.md) for the problems hit while building this, what caused each one, and
how it was found. The most instructive:

- **The fix for the last project's problem had to be designed in.** Speculative decoding
  failed on the CPU because the matrix library's cost grew 3.5x from one row to two. The
  matmul kernel here was built around the opposite property, reading each weight once for
  up to 8 rows, and that is what made the same algorithm pay off.
- **Measure before optimizing.** A "14 ms of Python overhead" turned out to be first-run
  cost; the planned fix could have saved at most 0.5 ms.
- **Benchmarks on a shared machine need a method.** Timings swung by 6-9x while other
  jobs ran. Taking the fastest of several runs, measuring every compared setting the same way,
  and sanity-checking results against known clean numbers made them usable.

## License

MIT, see [LICENSE](LICENSE). The GPT-2 weights (downloaded separately) are OpenAI's, also MIT.
