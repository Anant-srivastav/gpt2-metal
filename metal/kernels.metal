// GPU kernels for a GPT-2 forward pass, in Metal Shading Language.
//
// Vocabulary:
//   thread       one instance of a kernel
//   simdgroup    32 threads that run in lock-step and can share values cheaply (simd_sum, ...)
//   threadgroup  a few simdgroups that share fast on-chip memory and can wait for each other
//
// Matrices are row-major float32. Shapes in comments: M = new tokens in this pass,
// C = n_embd, D = head size, T = tokens seen so far (cached + new).

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------------------
// Matrix multiply for FEW rows:  y[m, n] = sum_k x[m, k] * w[n, k] + b[n]
//
// Generating text multiplies a handful of token vectors (M = 1..8) by big weight matrices.
// That is limited by how fast the weights stream from memory, not by arithmetic. So this
// kernel reads every weight ONCE and multiplies it against all M rows while it is in a
// register. That way, M = 8 rows cost about the same as M = 1. Speculative decoding
// needs exactly this.
//
// w is stored one OUTPUT per row, (N, K), so the 32 threads of a simdgroup read one
// contiguous row together, 4 floats each per step: perfectly coalesced loads.
// Each simdgroup computes ROWS outputs; partial sums are combined with simd_sum.
//
// M is a template parameter so the compiler fully unrolls the loops over rows and keeps
// every accumulator in registers. One kernel is compiled per M: matmul_1 .. matmul_8.
//
// mode 0: y = r      mode 1: y = gelu(r)      mode 2: y += r   (adds onto the residual)

constant constexpr int ROWS = 4;

static inline float gelu(float x) {
    // GPT-2's tanh approximation, as in gpt2/model.py.
    return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

template <int M>
kernel void matmul(device const float *x    [[buffer(0)]],   // (M, K)
                   device const float *w    [[buffer(1)]],   // (N, K)
                   device const float *b    [[buffer(2)]],   // (N)
                   device float       *y    [[buffer(3)]],   // (M, N)
                   constant int       &K    [[buffer(4)]],
                   constant int       &N    [[buffer(5)]],
                   constant int       &mode [[buffer(6)]],
                   uint group  [[threadgroup_position_in_grid]],
                   uint sg     [[simdgroup_index_in_threadgroup]],
                   uint n_sg   [[simdgroups_per_threadgroup]],
                   uint lane   [[thread_index_in_simdgroup]])
{
    const int n0 = (int(group) * int(n_sg) + int(sg)) * ROWS;
    if (n0 >= N) return;
    const int K4 = K / 4;
    device const float4 *x4 = (device const float4 *)x;

    float acc[ROWS][M];
    for (int r = 0; r < ROWS; r++)
        for (int m = 0; m < M; m++)
            acc[r][m] = 0.0f;

    for (int k = int(lane); k < K4; k += 32) {
        float4 xv[M];
        for (int m = 0; m < M; m++)
            xv[m] = x4[m * K4 + k];
        for (int r = 0; r < ROWS; r++) {
            const int n = min(n0 + r, N - 1);                 // past the end: recompute the last row, never stored
            const float4 wv = ((device const float4 *)(w + size_t(n) * K))[k];
            for (int m = 0; m < M; m++)
                acc[r][m] += dot(wv, xv[m]);
        }
    }

    for (int r = 0; r < ROWS; r++) {
        const int n = n0 + r;
        for (int m = 0; m < M; m++) {
            const float s = simd_sum(acc[r][m]);
            if (lane == 0 && n < N) {
                const float v = s + b[n];
                device float *out = y + size_t(m) * N + n;
                if (mode == 2)      *out += v;
                else if (mode == 1) *out = gelu(v);
                else                *out = v;
            }
        }
    }
}

#define MATMUL(M) template [[host_name("matmul_" #M)]] kernel void matmul<M>( \
    device const float *, device const float *, device const float *, device float *, \
    constant int &, constant int &, constant int &, uint, uint, uint, uint);
MATMUL(1) MATMUL(2) MATMUL(3) MATMUL(4) MATMUL(5) MATMUL(6) MATMUL(7) MATMUL(8)

// ---------------------------------------------------------------------------------------
// Layer norm: one simdgroup per row. Mean first, then variance around it (two passes,
// which is more accurate than E[x^2] - E[x]^2).

kernel void layer_norm(device const float *x [[buffer(0)]],     // (rows, C)
                       device const float *g [[buffer(1)]],
                       device const float *b [[buffer(2)]],
                       device float       *y [[buffer(3)]],     // (rows, C)
                       constant int       &C [[buffer(4)]],
                       uint row  [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]])
{
    device const float *xr = x + size_t(row) * C;
    float s = 0.0f;
    for (int c = int(lane); c < C; c += 32) s += xr[c];
    const float mean = simd_sum(s) / C;
    float v = 0.0f;
    for (int c = int(lane); c < C; c += 32) { const float d = xr[c] - mean; v += d * d; }
    const float inv = 1.0f / precise::sqrt(simd_sum(v) / C + 1e-5f);
    device float *yr = y + size_t(row) * C;
    for (int c = int(lane); c < C; c += 32) yr[c] = g[c] * (xr[c] - mean) * inv + b[c];
}

// ---------------------------------------------------------------------------------------
// Token + position embedding:  x[m, c] = wte[ids[m], c] + wpe[pos0 + m, c]

kernel void embed(device const int   *ids  [[buffer(0)]],
                  device const float *wte  [[buffer(1)]],
                  device const float *wpe  [[buffer(2)]],
                  device float       *x    [[buffer(3)]],
                  constant int       &C    [[buffer(4)]],
                  constant int       &pos0 [[buffer(5)]],
                  uint2 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), m = int(gid.y);
    if (c >= C) return;
    x[size_t(m) * C + c] = wte[size_t(ids[m]) * C + c] + wpe[size_t(pos0 + m) * C + c];
}

// ---------------------------------------------------------------------------------------
// Copies the new tokens' keys and values out of the qkv buffer into the cache.
// Cache layout per layer: [head][position][D], so one head's keys are contiguous.

kernel void kv_write(device const float *qkv  [[buffer(0)]],    // (M, 3C): q | k | v
                     device float       *kc   [[buffer(1)]],    // (n_head, T_max, D)
                     device float       *vc   [[buffer(2)]],
                     constant int       &C    [[buffer(3)]],
                     constant int       &D    [[buffer(4)]],
                     constant int       &pos0 [[buffer(5)]],
                     constant int       &Tmax [[buffer(6)]],
                     uint2 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), m = int(gid.y);
    if (c >= C) return;
    const size_t dst = (size_t(c / D) * Tmax + pos0 + m) * D + c % D;
    kc[dst] = qkv[size_t(m) * 3 * C + C + c];
    vc[dst] = qkv[size_t(m) * 3 * C + 2 * C + c];
}

// ---------------------------------------------------------------------------------------
// Causal attention for one (head, new token) pair per threadgroup.
//
// New token m sits at position pos0 + m and may look at keys 0 .. pos0 + m.
//   1. scores[t] = q . k_t / sqrt(D), threads split over t
//   2. softmax: max and sum are combined across the threadgroup (simdgroup, then shared memory)
//   3. out[d] = sum_t p_t * v_t[d]: each thread owns one d and a slice of t; slices are added up
//
// Threadgroup memory (bound at index 0): scores[Tmax] | reduce[32] | partial[threads]

kernel void attention(device const float *qkv  [[buffer(0)]],
                      device const float *kc   [[buffer(1)]],
                      device const float *vc   [[buffer(2)]],
                      device float       *out  [[buffer(3)]],   // (M, C)
                      constant int       &C    [[buffer(4)]],
                      constant int       &D    [[buffer(5)]],
                      constant int       &pos0 [[buffer(6)]],
                      constant int       &Tmax [[buffer(7)]],
                      threadgroup float  *shm  [[threadgroup(0)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint  tid   [[thread_index_in_threadgroup]],
                      uint2 n_tid2 [[threads_per_threadgroup]],
                      uint  sg    [[simdgroup_index_in_threadgroup]],
                      uint  n_sg  [[simdgroups_per_threadgroup]],
                      uint  lane  [[thread_index_in_simdgroup]])
{
    const int h = int(group.x), m = int(group.y);
    const uint n_tid = n_tid2.x;                                 // threadgroups are 1-D
    const int T = pos0 + m + 1;                                  // causal: keys 0 .. pos0 + m
    threadgroup float *scores = shm;
    threadgroup float *reduce = shm + Tmax;
    threadgroup float *partial = shm + Tmax + 32;

    device const float *q = qkv + size_t(m) * 3 * C + h * D;
    device const float *K = kc + size_t(h) * Tmax * D;
    device const float *V = vc + size_t(h) * Tmax * D;
    const float scale = 1.0f / precise::sqrt(float(D));

    // 1. scores and their maximum
    float local_max = -INFINITY;
    for (int t = int(tid); t < T; t += int(n_tid)) {
        float s = 0.0f;
        for (int d = 0; d < D; d++) s += q[d] * K[size_t(t) * D + d];
        s *= scale;
        scores[t] = s;
        local_max = max(local_max, s);
    }
    local_max = simd_max(local_max);
    if (lane == 0) reduce[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint i = 0; i < n_sg; i++) mx = max(mx, reduce[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);             // everyone has read reduce[]

    // 2. exponentials and their sum
    float local_sum = 0.0f;
    for (int t = int(tid); t < T; t += int(n_tid)) {
        const float e = precise::exp(scores[t] - mx);
        scores[t] = e;
        local_sum += e;
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0) reduce[sg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < n_sg; i++) total += reduce[i];

    // 3. weighted sum of values
    const int d = int(tid) % D, slice = int(tid) / D, n_slices = int(n_tid) / D;
    float acc = 0.0f;
    for (int t = slice; t < T; t += n_slices) acc += scores[t] * V[size_t(t) * D + d];
    partial[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice == 0) {
        float s = 0.0f;
        for (int i = 0; i < n_slices; i++) s += partial[i * D + d];
        out[size_t(m) * C + h * D + d] = s / total;
    }
}
