# Build log

Problems hit while building this project, and what caused each one.

## 1. Metal rejected the attention kernel's signature

- **Symptom:** kernel compilation failed: "expecting input declarations with either all
  scalar types or all vector types with the same number of elements".
- **Cause:** the kernel took its threadgroup position as a `uint2` (head, token) but the
  threadgroup size as a plain `uint`. Metal requires every grid-position argument of a
  kernel to have the same number of dimensions.
- **Fix:** take the threadgroup size as `uint2` too and use its `.x` (threadgroups are 1-D).

## 2. Kernel tests passed on the first try, so they were checked

- 12 kernel tests passed at once. Tests that never failed might not be able to.
- **Check:** made the causal mask wrong on purpose (every new token sees only up to the
  first new token). 4 of 5 attention tests failed. The fifth checks a single new token,
  where the mask truly makes no difference. The tests were restored.

## 3. "14 ms of Python overhead per token" that did not exist

- **Symptom:** the first GPU run of GPT-2 small took 20.8 ms per token, of which the GPU
  was busy only 6.3 ms. It looked like recording ~100 kernel launches from Python cost 14 ms.
- **How it was found:** before writing a fix (replaying pre-recorded launches from C),
  the time was split into recording and waiting, measured after a warm-up: 3.6 ms per
  token, of which 0.5 ms was recording and 2.9 ms GPU work.
- **Cause:** one-off first-run costs. Metal prepares each kernel for the GPU on first
  use, freshly allocated memory is touched for the first time, and the GPU raises its clock.
- **Lesson:** the same mistake as entry 1 of the serving engine's log. Always warm up
  before timing, and measure the part you plan to optimize before optimizing it.

## 4. A busy machine makes wall-clock timings meaningless

- **Symptom:** a GPT-2 medium pass measured 9.5 *seconds* once, and GPT-2 small passes took
  25-33 ms where they had taken 3.6 ms minutes earlier.
- **Cause:** other programs on the Mac (model evaluations, a dev server, a prefetch script)
  had filled the 24 GB of RAM; 18.9 GB had gone to swap. Every page of weights could be
  on disk when needed.
- **What was done:** kernel benchmarks use the GPU's own timestamps
  (`GPUEndTime - GPUStartTime`), which only count time on the GPU. End-to-end benchmarks
  are run when the machine is quiet, and the README says so.

## 5. Speculative decoding crashed at k = 8

- **Symptom:** `ValueError: all_logits supports at most 16 new tokens` in the first round.
- **Cause:** the output-logits buffer held 16 rows. In the first round the target reads
  the whole prompt plus k guesses in one pass, and speculative decoding asks for the logits
  of all of them. A 12-token prompt plus 8 guesses is 20 rows.
- **Fix:** the output layer now runs 16 rows at a time, as extra small GPU batches when
  needed, so any number of rows works. A test forces several chunks on the tiny model.

## 6. The PyTorch reference was missing weights, and still produced text

- **Symptom:** `bench_decode.py` reported that PyTorch's tokens differed from NumPy's.
  Its speed looked plausible.
- **How it was found:** compared logits directly. The largest difference was 162, and
  the generated text turned into "super super super ...". Loading reported 12 missing keys,
  all named `h.N.attn.c_attn.bias`.
- **Cause:** to skip GPT-2's stored attention masks (`h.N.attn.bias`), the loader dropped
  every name ending in `attn.bias`, which also matches `h.N.attn.c_attn.bias`, the
  query/key/value biases. PyTorch silently kept its random initial biases.
- **Fix:** match `.attn.bias`, with the dot. Now no keys are missing, logits differ by at most
  0.0003, and all three engines produce identical tokens. The benchmark was rerun.
- **Lesson:** check that a baseline computes the right thing before comparing speeds with
  it, and never ignore the missing-keys list that `load_state_dict(strict=False)` returns.

## 7. Benchmarking on a machine that was not quiet

- Other jobs (a 3B-model run on the GPU, a training run, model evaluations) kept running
  through the final measurements. Over four runs of the speculative benchmark, GPT-2 small
  alone measured 278, 154, 139 and 47 tokens/s, and one setting stalled for minutes.
- **A median did not help:** the slowdowns lasted longer than one run, so the median of 3
  was still disturbed.
- **What worked:**
  1. Report the *fastest* of several runs. Interference only ever slows a run down, so the
     fastest run is the least disturbed (the reasoning behind Python's `timeit`).
  2. Measure every compared setting, including the baseline, the same way and in the same
     session, so speed-ups stay meaningful even when absolute speeds are depressed.
  3. Sanity-check results against numbers measured on a quiet GPU (for example matmul
     bandwidth must reach 150 GB/s), and throw away runs that fail.
  4. Check results against a model: from the measured pass costs, k = 3 should give about
     1.5x. The three undisturbed measurements, 1.27-1.47x, fit that.
- The README states that these conditions applied.
