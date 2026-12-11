"""
A GPT-2 forward pass with a key/value cache.

gpt2(ids) recomputes every token on every call. During generation only one token is
new per step, and old tokens are needed only through their k and v vectors, which
never change (the causal mask stops old tokens from seeing new ones). So each layer
saves its k and v, and a new token computes only its own row.
"""

import numpy as np

from gpt2.model import (attention, causal_mask, ffn, layer_norm, linear, merge_heads,
                        split_heads)


def _mha_cached(x, c_attn, c_proj, n_head, kv):
    # x: (T_new, n_embd). kv: None or (k, v), each (n_head, T_old, d).
    qkv = linear(x, **c_attn)
    q, k, v = (split_heads(part, n_head) for part in np.split(qkv, 3, axis=-1))
    if kv is not None:
        k = np.concatenate([kv[0], k], axis=1)                      # (n_head, T_old + T_new, d)
        v = np.concatenate([kv[1], v], axis=1)
    mask = causal_mask(q.shape[1], k.shape[1], x.dtype)             # (T_new, T_total)
    out = attention(q, k, v, mask)
    return linear(merge_heads(out), **c_proj), (k, v)


def gpt2_cached(new_ids, params, n_head, cache=None):
    """
    Feeds in only the tokens not seen yet. Returns (logits for those tokens, new cache).
    The logits equal the matching rows of gpt2(all ids so far, params, n_head).

    cache = {"n": tokens seen so far, "kv": [(k, v) per layer]}. A new cache object is
    returned each time; the one passed in is left untouched.
    """
    if cache is None:
        cache = {"n": 0, "kv": [None] * len(params["blocks"])}
    n_seen = cache["n"]
    new_cache = {"n": n_seen + len(new_ids), "kv": []}

    positions = np.arange(n_seen, n_seen + len(new_ids))            # continue, don't restart at 0
    x = params["wte"][new_ids] + params["wpe"][positions]
    for block, kv in zip(params["blocks"], cache["kv"]):
        a, kv = _mha_cached(layer_norm(x, **block["ln_1"]), **block["attn"], n_head=n_head, kv=kv)
        new_cache["kv"].append(kv)
        x = x + a
        x = x + ffn(layer_norm(x, **block["ln_2"]), **block["mlp"])
    x = layer_norm(x, **params["ln_f"])
    return x @ params["wte"].T, new_cache
