"""
GPT-2's byte-pair-encoding (BPE) tokenizer.

Text -> UTF-8 bytes -> one stand-in character per byte -> merged pieces -> ids.
The two helpers at the top reproduce historical details of how GPT-2 was built.
"""

import json

import regex


def bytes_to_unicode():
    """
    Returns a dict {byte value (0..255): one printable character}.

    BPE works on bytes, but GPT-2's vocab file stores tokens as text. Some bytes
    (space, newline, control codes) are invisible or awkward in a text file, so each
    of the 256 byte values gets a visible stand-in character. Ordinary printable
    characters stand for themselves. The space byte becomes 'Ġ', which is why GPT-2
    tokens so often start with that letter.
    """
    keep = (list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1)))
    mapping = {}
    extra = 0
    for b in range(256):
        if b in keep:
            mapping[b] = chr(b)
        else:
            mapping[b] = chr(256 + extra)
            extra += 1
    return mapping


_PRETOKENIZE = regex.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def pretokenize(text):
    """
    Splits text into chunks; BPE then runs inside each chunk and never across two.
    A leading space stays attached to the word after it.

        pretokenize("Hello world, it's 42!")
        -> ['Hello', ' world', ',', ' it', "'s", ' 42', '!']
    """
    return _PRETOKENIZE.findall(text)


class Tokenizer:
    """Turns text into a list of token ids and back."""

    def __init__(self, vocab, merges):
        # vocab:  {token string: id}, token strings written with the stand-in characters
        # merges: list of (left, right) pairs, best priority first
        self.vocab = vocab
        self.id_to_token = {i: token for token, i in vocab.items()}
        self.ranks = {tuple(pair): rank for rank, pair in enumerate(merges)}
        self.byte_to_sym = bytes_to_unicode()
        self.sym_to_byte = {sym: b for b, sym in self.byte_to_sym.items()}
        self._bpe_cache = {}          # the same words come up again and again

    @classmethod
    def from_files(cls, vocab_path, merges_path):
        with open(vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)
        with open(merges_path, encoding="utf-8") as f:
            lines = f.read().split("\n")[1:]          # line 0 is a version comment
        merges = [tuple(line.split()) for line in lines if line.strip()]
        return cls(vocab, merges)

    def bpe(self, word):
        """'hello' -> ['hell', 'o']: repeatedly merge the best-ranked adjacent pair."""
        if word in self._bpe_cache:
            return list(self._bpe_cache[word])
        pieces = list(word)
        while len(pieces) > 1:
            pairs = set(zip(pieces, pieces[1:]))
            best = min(pairs, key=lambda pair: self.ranks.get(pair, float("inf")))
            if best not in self.ranks:
                break                                  # nothing left that may be merged
            merged, i = [], 0
            while i < len(pieces):
                if i < len(pieces) - 1 and (pieces[i], pieces[i + 1]) == best:
                    merged.append(pieces[i] + pieces[i + 1])
                    i += 2                             # skip past the pair just merged
                else:
                    merged.append(pieces[i])
                    i += 1
            pieces = merged
        self._bpe_cache[word] = tuple(pieces)
        return pieces

    def encode(self, text):
        ids = []
        for chunk in pretokenize(text):
            word = "".join(self.byte_to_sym[b] for b in chunk.encode("utf-8"))
            ids.extend(self.vocab[piece] for piece in self.bpe(word))
        return ids

    def decode(self, ids):
        symbols = "".join(self.id_to_token[i] for i in ids)
        raw = bytes(self.sym_to_byte[sym] for sym in symbols)
        # A model can emit half of a multi-byte character; that must not crash.
        return raw.decode("utf-8", errors="replace")
