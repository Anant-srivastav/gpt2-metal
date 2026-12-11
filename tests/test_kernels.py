"""Each kernel against the NumPy code it replaces, on random inputs."""

import unittest

import numpy as np

from gpt2.model import attention as np_attention
from gpt2.model import causal_mask, gelu, layer_norm, merge_heads, split_heads
from metal import ops
from metal.runtime import GPU

GPU_ = GPU()
RNG = np.random.default_rng(0)


def rand(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def run(fn):
    GPU_.begin()
    fn()
    GPU_.end()


class TestMatmul(unittest.TestCase):
    def check(self, M, K, N, mode):
        x, w, b, y0 = rand(M, K), rand(N, K), rand(N), rand(M, N)
        bx, bw, bb, by = (GPU_.upload(a) for a in (x, w, b, y0))
        run(lambda: ops.matmul(GPU_, bx, bw, bb, by, M, K, N, mode))
        ref = x.astype(np.float64) @ w.T.astype(np.float64) + b
        ref = {0: ref, 1: gelu(ref), 2: y0 + ref}[mode]
        np.testing.assert_allclose(by.numpy(shape=(M, N)), ref, rtol=1e-4, atol=1e-3)

    def test_every_row_count(self):
        for M in range(1, 9):
            self.check(M, 64, 40, 0)

    def test_more_than_eight_rows(self):
        self.check(19, 32, 24, 0)

    def test_n_not_a_multiple_of_the_tile(self):
        # 37 outputs: the last simdgroup has outputs past the end that must not be written.
        self.check(3, 16, 37, 0)

    def test_gelu_and_residual_modes(self):
        self.check(4, 64, 64, 1)
        self.check(4, 64, 64, 2)

    def test_real_sizes(self):
        self.check(5, 1024, 4096, 0)


class TestLayerNormEmbed(unittest.TestCase):
    def test_layer_norm(self):
        x, g, b = rand(6, 1024) * 3 + 1, rand(1024), rand(1024)
        bx, bg, bb, by = GPU_.upload(x), GPU_.upload(g), GPU_.upload(b), GPU_.buffer(x.nbytes)
        run(lambda: ops.layer_norm(GPU_, bx, bg, bb, by, 6, 1024))
        np.testing.assert_allclose(by.numpy(shape=(6, 1024)), layer_norm(x, g, b), atol=1e-4)

    def test_embed_with_position_offset(self):
        wte, wpe = rand(50, 16), rand(30, 16)
        ids = np.array([3, 0, 49, 7], dtype=np.int32)
        bi, bt, bp, bx = GPU_.upload(ids), GPU_.upload(wte), GPU_.upload(wpe), GPU_.buffer(4 * 16 * 4)
        run(lambda: ops.embed(GPU_, bi, bt, bp, bx, 4, 16, pos0=5))
        np.testing.assert_array_equal(bx.numpy(shape=(4, 16)), wte[ids] + wpe[5:9])


class TestAttention(unittest.TestCase):
    def check(self, n_cached, M, n_head=4, D=64, t_max=128):
        # Fill the cache with keys/values for n_cached earlier tokens, then add M new ones.
        C = n_head * D
        old_k, old_v = rand(n_cached, C), rand(n_cached, C)
        qkv = rand(M, 3 * C)
        kc, vc = GPU_.buffer(n_head * t_max * D * 4), GPU_.buffer(n_head * t_max * D * 4)
        for name, old, buf in (("k", old_k, kc), ("v", old_v, vc)):
            cache = buf.numpy(shape=(n_head, t_max, D))
            cache[:, :n_cached] = split_heads(old, n_head) if n_cached else 0
        bq, out = GPU_.upload(qkv), GPU_.buffer(M * C * 4)

        def go():
            ops.kv_write(GPU_, bq, kc, vc, M, C, D, n_cached, t_max)
            ops.attention(GPU_, bq, kc, vc, out, M, C, D, n_cached, t_max)
        run(go)

        q, k, v = np.split(qkv, 3, axis=1)
        k_all = np.concatenate([old_k, k]) if n_cached else k
        v_all = np.concatenate([old_v, v]) if n_cached else v
        ref = merge_heads(np_attention(split_heads(q, n_head), split_heads(k_all, n_head),
                                       split_heads(v_all, n_head),
                                       causal_mask(M, n_cached + M, np.float32)))
        np.testing.assert_allclose(out.numpy(shape=(M, C)), ref, atol=2e-5)

    def test_prefill(self):
        self.check(0, 7)

    def test_decode_one_token(self):
        self.check(40, 1)

    def test_several_new_tokens_after_cache(self):
        # The case speculative decoding uses: k guesses checked after a long history.
        self.check(100, 5)

    def test_more_keys_than_threads(self):
        self.check(300, 2, t_max=512)

    def test_small_heads(self):
        self.check(3, 4, n_head=2, D=4, t_max=16)


if __name__ == "__main__":
    unittest.main()
