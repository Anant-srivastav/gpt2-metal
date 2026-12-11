"""The whole GPU model against the NumPy model."""

import os
import unittest

import numpy as np

from gpt2.generate import generate
from gpt2.model import gpt2
from metal.gpt2_gpu import GPUGPT2
from metal.runtime import GPU
from tests.helpers import TINY, tiny_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU_ = GPU()


def tiny_gpu():
    return GPUGPT2(GPU_, tiny_params(), TINY["n_head"])


class TestTinyModel(unittest.TestCase):
    # The tiny model is float64 on the CPU and float32 on the GPU, so compare loosely.
    def test_prefill_all_logits(self):
        ids = [1, 5, 2, 7, 3, 9]
        out = tiny_gpu().logits(ids, all_logits=True)
        np.testing.assert_allclose(out, gpt2(ids, tiny_params(), TINY["n_head"]), atol=2e-4)

    def test_one_token_at_a_time(self):
        ids, m = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3], tiny_gpu()
        for n in range(1, len(ids) + 1):
            np.testing.assert_allclose(m.logits(ids[:n]),
                                       gpt2(ids[:n], tiny_params(), TINY["n_head"])[-1], atol=2e-4)

    def test_rollback_then_continue(self):
        # Feed 8 tokens, forget the last 3, feed different ones: the cache must not keep
        # the forgotten keys and values. This is what speculative decoding does on rejection.
        m = tiny_gpu()
        m.logits([1, 2, 3, 4, 5, 6, 7, 8])
        m.rollback(5)
        out = m.logits([1, 2, 3, 4, 5, 0, 0], all_logits=True)
        ref = gpt2([1, 2, 3, 4, 5, 0, 0], tiny_params(), TINY["n_head"])[-2:]
        np.testing.assert_allclose(out, ref, atol=2e-4)

    def test_all_logits_for_more_rows_than_one_output_batch(self):
        # The output layer runs a few rows at a time: 15 rows in chunks of 4 needs 4 batches.
        import metal.gpt2_gpu as g
        ids = [i % 11 for i in range(1, 16)]
        old, g.MAX_LOGIT_ROWS = g.MAX_LOGIT_ROWS, 4             # force several chunks
        try:
            out = tiny_gpu().logits(ids, all_logits=True)
        finally:
            g.MAX_LOGIT_ROWS = old
        np.testing.assert_allclose(out, gpt2(ids, tiny_params(), TINY["n_head"]), atol=2e-4)

    def test_too_many_tokens(self):
        with self.assertRaises(ValueError):
            tiny_gpu().logits(list(range(10)) * 2)         # 20 > n_ctx of 16


def _have(name):
    return os.path.exists(os.path.join(ROOT, "weights", name, "model.safetensors"))


@unittest.skipUnless(_have("gpt2"), "GPT-2 weights not downloaded")
class TestRealGPT2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpt2.weights import load_gpt2
        cls.tok, cls.params = load_gpt2(os.path.join(ROOT, "weights", "gpt2"))
        cls.m = GPUGPT2(GPU_, cls.params, 12)

    def test_logits_close_to_numpy(self):
        ids = self.tok.encode("The capital of France is Paris, and the capital of Spain is")
        self.m.reset()
        out = self.m.logits(ids, all_logits=False)
        ref = gpt2(ids, self.params, 12)[-1]
        self.assertLess(np.abs(out - ref).max(), 2e-3)

    def test_greedy_text_identical_to_cpu(self):
        ids = self.tok.encode("Alan Turing theorized that computers would one day become")
        self.m.reset()
        seq = list(ids)
        for _ in range(30):
            seq.append(int(np.argmax(self.m.logits(seq))))
        self.assertEqual(seq[len(ids):], generate(ids, self.params, 12, 30, use_cache=True))


if __name__ == "__main__":
    unittest.main()
