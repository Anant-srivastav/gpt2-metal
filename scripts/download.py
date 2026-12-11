"""
Downloads GPT-2 weights from Hugging Face into weights/<model>/.

    python3 scripts/download.py               # GPT-2 small (124M), about 550 MB
    python3 scripts/download.py gpt2-medium   # GPT-2 medium (355M), about 1.5 GB

Each model needs vocab.json, merges.txt and model.safetensors. Both models share the
same tokenizer, so small and medium can be paired for speculative decoding.
"""

import os
import sys
import urllib.request

FILES = ["vocab.json", "merges.txt", "model.safetensors"]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights")


def _progress(blocks, block_size, total):
    done = blocks * block_size
    if total > 0:
        pct = min(100, done * 100 // total)
        sys.stdout.write(f"\r    {pct:3d}%  {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
    else:
        sys.stdout.write(f"\r    {done / 1e6:7.1f} MB")
    sys.stdout.flush()


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
    if model not in ("gpt2", "gpt2-medium"):
        sys.exit("model must be gpt2 or gpt2-medium")
    base = f"https://huggingface.co/openai-community/{model}/resolve/main/"
    dest = os.path.join(ROOT, model)
    os.makedirs(dest, exist_ok=True)
    for name in FILES:
        target = os.path.join(dest, name)
        if os.path.exists(target):
            print(f"{name}: already there, skipping")
            continue
        print(f"{name}: downloading")
        partial = target + ".part"
        urllib.request.urlretrieve(base + name, partial, _progress)
        os.replace(partial, target)
        print()
    print(f"Done. Files are in {os.path.normpath(dest)}")


if __name__ == "__main__":
    main()
