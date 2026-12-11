"""
Turning logits into text, one token at a time.
"""

import numpy as np

from gpt2.cache import gpt2_cached
from gpt2.model import gpt2, softmax


def top_k_filter(logits, k):
    """Keeps the k highest scores; everything else becomes -inf."""
    out = np.full(logits.shape, -np.inf)
    keep = np.argsort(logits)[::-1][:k]
    out[keep] = logits[keep]
    return out


def top_p_filter(logits, p):
    """Nucleus filtering: keeps the smallest set of top tokens whose probability reaches p."""
    probs = softmax(logits)
    order = np.argsort(probs)[::-1]                     # most likely first
    before = np.cumsum(probs[order]) - probs[order]     # probability mass ahead of each token
    keep = order[before < p]                            # the top token always survives
    out = np.full(logits.shape, -np.inf)
    out[keep] = logits[keep]
    return out


def sample(logits, rng, temperature=1.0, top_k=None, top_p=None):
    """Picks one token id from logits of shape (n_vocab,)."""
    if temperature == 0:
        return int(np.argmax(logits))                   # greedy: no randomness
    logits = np.asarray(logits, dtype=np.float64) / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    return int(rng.choice(len(logits), p=softmax(logits)))


def generate(prompt_ids, params, n_head, n_new, rng=None,
             temperature=0.0, top_k=None, top_p=None, use_cache=False):
    """Returns the n_new generated ids (without the prompt)."""
    n_ctx = params["wpe"].shape[0]
    if len(prompt_ids) + n_new > n_ctx:
        raise ValueError(f"{len(prompt_ids)} prompt + {n_new} new tokens exceed the context of {n_ctx}")

    ids = list(prompt_ids)
    cache, unseen = None, list(prompt_ids)              # with a cache, feed only unseen tokens
    for _ in range(n_new):
        if use_cache:
            logits, cache = gpt2_cached(unseen, params, n_head, cache)
        else:
            logits = gpt2(ids, params, n_head)
        next_id = sample(logits[-1], rng, temperature, top_k, top_p)
        ids.append(next_id)
        unseen = [next_id]
    return ids[len(prompt_ids):]
