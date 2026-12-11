"""Speculative decoding with both models on the GPU."""

import copy
import os
import unittest

import numpy as np

from gpt2.generate import generate
from gpt2.model import gpt2
from metal.gpt2_gpu import GPUGPT2
from metal.runtime import GPU
from speculative import probs, speculative_generate
from tests.helpers import TINY, tiny_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU_ = GPU()
N_HEAD = TINY["n_head"]


def other_tiny_params():
    """A second tiny model that agrees with the first only some of the time: the draft."""
    p = copy.deepcopy(tiny_params())
    p["wte"] = p["wte"] * 0.7
    p["blocks"][1]["mlp"]["c_proj"]["w"] = -p["blocks"][1]["mlp"]["c_proj"]["w"]
    return p


class TestTinyOnGPU(unittest.TestCase):
    def setUp(self):
        self.target = GPUGPT2(GPU_, tiny_params(), N_HEAD)
        self.draft = GPUGPT2(GPU_, other_tiny_params(), N_HEAD)

    def test_greedy_identical_to_target_alone(self):
        for k in (1, 3, 5):
            for prompt in ([1], [2, 3, 4], [9, 0, 1, 2, 3]):
                out, stats = speculative_generate(prompt, self.target, self.draft, 9, k=k)
                self.assertEqual(out, generate(prompt, tiny_params(), N_HEAD, 9, use_cache=True))

    def test_sampled_tokens_follow_the_target_distribution(self):
        temperature, prompt, n = 2.0, [4, 7], 4000
        rng = np.random.default_rng(0)
        counts = np.zeros(TINY["n_vocab"])
        for _ in range(n):
            out, _ = speculative_generate(prompt, self.target, self.draft, 2, k=1,
                                          temperature=temperature, rng=rng)
            counts[out[0]] += 1
        exact = probs(gpt2(prompt, tiny_params(), N_HEAD)[-1], temperature)
        self.assertLess(0.5 * np.abs(counts / n - exact).sum(), 0.035)


def _have(name):
    return os.path.exists(os.path.join(ROOT, "weights", name, "model.safetensors"))


@unittest.skipUnless(_have("gpt2") and _have("gpt2-medium"), "GPT-2 small and medium weights needed")
class TestRealModels(unittest.TestCase):
    def test_greedy_identical_to_medium_alone(self):
        from gpt2.weights import load_gpt2
        tok, small = load_gpt2(os.path.join(ROOT, "weights", "gpt2"))
        _, medium = load_gpt2(os.path.join(ROOT, "weights", "gpt2-medium"))
        target, draft = GPUGPT2(GPU_, medium, 16), GPUGPT2(GPU_, small, 12)
        ids = tok.encode("The history of the Roman Empire begins with")
        alone, _ = speculative_generate(ids, target, None, 40)
        for k in (2, 4, 8):
            fast, stats = speculative_generate(ids, target, draft, 40, k=k)
            self.assertEqual(fast, alone)
            self.assertGreater(stats["accepted"], 0)


if __name__ == "__main__":
    unittest.main()
