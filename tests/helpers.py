"""
Shared test helpers.

The tests use a tiny fake GPT-2 so they run instantly and need no download.
Its weights are a fixed pattern (no randomness), so the expected numbers written
in the tests are the same on every machine.
"""

import json
import struct

import numpy as np

TINY = dict(n_vocab=11, n_ctx=16, n_embd=8, n_head=2, n_layer=2)


def _fill(shape, k, scale=1.2):
    # A fixed scramble of whole numbers, so it is bit-for-bit identical everywhere.
    n = int(np.prod(shape))
    i = np.arange(n, dtype=np.int64) * 7919 + k * 104729
    u = (i * 2654435761 % 2**32) / 2**32          # spread over [0, 1)
    return ((u - 0.5) * 2 * scale).reshape(shape)


def tiny_params():
    """A 2-layer, 8-dimensional model in the tree layout described in the README."""
    v, c, e = TINY["n_vocab"], TINY["n_ctx"], TINY["n_embd"]
    params = {
        "wte": _fill((v, e), 1),
        "wpe": _fill((c, e), 2),
        "blocks": [],
        "ln_f": {"g": 1.0 + _fill((e,), 3), "b": _fill((e,), 4)},
    }
    for i in range(TINY["n_layer"]):
        s = 10 * (i + 1)
        params["blocks"].append({
            "ln_1": {"g": 1.0 + _fill((e,), s + 1), "b": _fill((e,), s + 2)},
            "attn": {
                "c_attn": {"w": _fill((e, 3 * e), s + 3), "b": _fill((3 * e,), s + 4)},
                "c_proj": {"w": _fill((e, e), s + 5), "b": _fill((e,), s + 6)},
            },
            "ln_2": {"g": 1.0 + _fill((e,), s + 7), "b": _fill((e,), s + 8)},
            "mlp": {
                "c_fc": {"w": _fill((e, 4 * e), s + 9), "b": _fill((4 * e,), s + 10)},
                "c_proj": {"w": _fill((4 * e, e), s + 11), "b": _fill((e,), s + 12)},
            },
        })
    return params


def to_flat_names(params):
    """The tiny model under the flat names that a real GPT-2 .safetensors file uses."""
    flat = {"wte.weight": params["wte"], "wpe.weight": params["wpe"],
            "ln_f.weight": params["ln_f"]["g"], "ln_f.bias": params["ln_f"]["b"]}
    for i, blk in enumerate(params["blocks"]):
        p = f"h.{i}."
        flat[p + "ln_1.weight"] = blk["ln_1"]["g"]
        flat[p + "ln_1.bias"] = blk["ln_1"]["b"]
        flat[p + "attn.c_attn.weight"] = blk["attn"]["c_attn"]["w"]
        flat[p + "attn.c_attn.bias"] = blk["attn"]["c_attn"]["b"]
        flat[p + "attn.c_proj.weight"] = blk["attn"]["c_proj"]["w"]
        flat[p + "attn.c_proj.bias"] = blk["attn"]["c_proj"]["b"]
        flat[p + "ln_2.weight"] = blk["ln_2"]["g"]
        flat[p + "ln_2.bias"] = blk["ln_2"]["b"]
        flat[p + "mlp.c_fc.weight"] = blk["mlp"]["c_fc"]["w"]
        flat[p + "mlp.c_fc.bias"] = blk["mlp"]["c_fc"]["b"]
        flat[p + "mlp.c_proj.weight"] = blk["mlp"]["c_proj"]["w"]
        flat[p + "mlp.c_proj.bias"] = blk["mlp"]["c_proj"]["b"]
        # Real files also carry a copy of the causal mask. It is not a weight.
        flat[p + "attn.bias"] = np.tril(np.ones((1, 1, 4, 4)))
    return flat


_DTYPE_NAMES = {np.dtype("float32"): "F32", np.dtype("float64"): "F64", np.dtype("int64"): "I64"}


def write_safetensors(path, tensors, metadata=None):
    """Writes {name: array} to a .safetensors file."""
    header, chunks, offset = {}, [], 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes()
        header[name] = {"dtype": _DTYPE_NAMES[arr.dtype], "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for raw in chunks:
            f.write(raw)


def trees_allclose(a, b, atol=1e-6):
    """True if two nested trees of dicts/lists/arrays have the same structure and values."""
    if isinstance(a, dict):
        return (isinstance(b, dict) and a.keys() == b.keys()
                and all(trees_allclose(a[k], b[k], atol) for k in a))
    if isinstance(a, (list, tuple)):
        return (isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(trees_allclose(x, y, atol) for x, y in zip(a, b)))
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.allclose(a, b, atol=atol))
