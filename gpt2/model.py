"""
The GPT-2 forward pass in NumPy.

Shapes used in the comments:
    T        number of tokens in the input
    n_embd   size of each token's vector (768 in real GPT-2)
    n_vocab  number of possible tokens (50257 in real GPT-2)
"""

import math

import numpy as np


def gelu(x):
    # GPT-2 uses the tanh approximation, not the exact erf form.
    # math.sqrt gives a plain Python float. np.sqrt would give a float64 scalar, which
    # silently turns float32 activations into float64 and makes everything after it slow.
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def softmax(x):
    # Subtracting the max leaves the result unchanged and stops exp from overflowing.
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def layer_norm(x, g, b, eps=1e-5):
    # x: (..., n_embd) -> same shape, each vector normalised to mean 0 / variance 1.
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return g * (x - mean) / np.sqrt(var + eps) + b


def linear(x, w, b):
    # x: (..., n_in)   w: (n_in, n_out)   ->   (..., n_out)
    return x @ w + b


def attention(q, k, v, mask):
    # q: (..., T_q, d)   k: (..., T_k, d)   v: (..., T_k, d_v)   mask: (T_q, T_k)
    # Any leading axes (such as one per head) are carried along by broadcasting.
    scores = q @ np.swapaxes(k, -1, -2) / math.sqrt(q.shape[-1])      # (..., T_q, T_k)
    return softmax(scores + mask) @ v                               # (..., T_q, d_v)


def causal_mask(n_query, n_key, dtype=np.float64):
    # The queries are the LAST n_query of the n_key tokens. 0 = may look, -1e10 = may not.
    allowed = np.tri(n_query, n_key, k=n_key - n_query, dtype=bool)
    return np.where(allowed, 0.0, -1e10).astype(dtype)


def split_heads(x, n_head):
    # (T, n_embd) -> (n_head, T, n_embd / n_head)
    t, n_embd = x.shape
    return x.reshape(t, n_head, n_embd // n_head).transpose(1, 0, 2)


def merge_heads(x):
    # (n_head, T, d) -> (T, n_head * d)
    n_head, t, d = x.shape
    return x.transpose(1, 0, 2).reshape(t, n_head * d)


def mha(x, c_attn, c_proj, n_head):
    # Multi-head causal self-attention. x: (T, n_embd) -> (T, n_embd)
    t = x.shape[0]
    qkv = linear(x, **c_attn)                                       # (T, 3 * n_embd)
    q, k, v = (split_heads(part, n_head) for part in np.split(qkv, 3, axis=-1))
    out = attention(q, k, v, causal_mask(t, t, x.dtype))            # (n_head, T, d)
    return linear(merge_heads(out), **c_proj)                       # (T, n_embd)


def ffn(x, c_fc, c_proj):
    # (T, n_embd) -> (T, 4 * n_embd) -> (T, n_embd)
    return linear(gelu(linear(x, **c_fc)), **c_proj)


def transformer_block(x, block, n_head):
    # Pre-norm: normalise, transform, then add back onto the residual stream.
    x = x + mha(layer_norm(x, **block["ln_1"]), **block["attn"], n_head=n_head)
    x = x + ffn(layer_norm(x, **block["ln_2"]), **block["mlp"])
    return x


def gpt2(ids, params, n_head):
    # ids: list of T ints -> logits (T, n_vocab)
    x = params["wte"][ids] + params["wpe"][np.arange(len(ids))]     # (T, n_embd)
    for block in params["blocks"]:
        x = transformer_block(x, block, n_head)
    x = layer_norm(x, **params["ln_f"])
    return x @ params["wte"].T                  # the embedding table doubles as the output layer
