"""
Loading GPT-2's weights from a .safetensors file, without the safetensors library.

File layout:
    bytes 0..7    one unsigned 64-bit little-endian integer N
    next N bytes  a JSON header: {name: {"dtype", "shape", "data_offsets": [begin, end]}}
    the rest      raw little-endian numbers; offsets count from the end of the header
"""

import json
import struct

import numpy as np

_DTYPES = {"F32": np.float32, "F64": np.float64}


def load_safetensors(path):
    """Returns {tensor name: np.ndarray}."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
        data = f.read()

    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] not in _DTYPES:
            raise ValueError(f"unsupported dtype {info['dtype']!r} for tensor {name!r}")
        dtype = np.dtype(_DTYPES[info["dtype"]])
        begin, end = info["data_offsets"]
        arr = np.frombuffer(data[begin:end], dtype=dtype.newbyteorder("<"))
        # astype copies, which makes the array writable and native-endian.
        tensors[name] = arr.reshape(info["shape"]).astype(dtype)
    return tensors


def build_params(tensors):
    """Flat names like 'h.3.attn.c_attn.weight' -> the nested tree the model code uses."""
    n_layer = 1 + max(int(name.split(".")[1]) for name in tensors if name.startswith("h."))

    def linear(prefix):
        return {"w": tensors[prefix + ".weight"], "b": tensors[prefix + ".bias"]}

    def norm(prefix):
        return {"g": tensors[prefix + ".weight"], "b": tensors[prefix + ".bias"]}

    blocks = []
    for i in range(n_layer):
        h = f"h.{i}."
        blocks.append({
            "ln_1": norm(h + "ln_1"),
            # 'h.{i}.attn.bias' also exists in real files: a stored mask, not a weight.
            "attn": {"c_attn": linear(h + "attn.c_attn"), "c_proj": linear(h + "attn.c_proj")},
            "ln_2": norm(h + "ln_2"),
            "mlp": {"c_fc": linear(h + "mlp.c_fc"), "c_proj": linear(h + "mlp.c_proj")},
        })
    return {
        "wte": tensors["wte.weight"],
        "wpe": tensors["wpe.weight"],
        "blocks": blocks,
        "ln_f": norm("ln_f"),
    }


def load_gpt2(weights_dir):
    """Convenience: (tokenizer, params) from a folder holding the three downloaded files."""
    import os

    from gpt2.tokenizer import Tokenizer

    tokenizer = Tokenizer.from_files(os.path.join(weights_dir, "vocab.json"),
                                     os.path.join(weights_dir, "merges.txt"))
    params = build_params(load_safetensors(os.path.join(weights_dir, "model.safetensors")))
    return tokenizer, params
