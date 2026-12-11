"""
GPT-2 running on the GPU, one sequence, with a key/value cache that can roll back.

The interface matches what speculative decoding needs:
    logits(ids, all_logits)   feed the tokens of ids not cached yet, return their logits
    rollback(n)               forget everything after the first n tokens
    reset()                   forget everything

One call to logits() records the whole forward pass (about 8 kernel launches per layer)
into one GPU command batch, submits it once, and waits once.
"""

import numpy as np

from metal import ops

F32 = 4
MAX_LOGIT_ROWS = 16          # rows of logits computed per output-layer batch


class GPUGPT2:
    def __init__(self, gpu, params, n_head):
        self.gpu, self.n_head = gpu, n_head
        self.n_vocab, self.C = params["wte"].shape
        self.n_ctx = params["wpe"].shape[0]
        self.D = self.C // n_head
        self.n_cached = 0
        self.last_gpu_seconds = 0.0
        up = lambda a: gpu.upload(np.asarray(a, dtype=np.float32))

        # The kernels want each weight as (outputs, inputs): the transpose of GPT-2's layout.
        def linear(p):
            return up(np.asarray(p["w"]).T), up(p["b"])

        self.wte, self.wpe = up(params["wte"]), up(params["wpe"])
        self.no_bias = up(np.zeros(self.n_vocab))
        self.ln_f = (up(params["ln_f"]["g"]), up(params["ln_f"]["b"]))
        self.layers = []
        for blk in params["blocks"]:
            self.layers.append({
                "ln_1": (up(blk["ln_1"]["g"]), up(blk["ln_1"]["b"])),
                "c_attn": linear(blk["attn"]["c_attn"]),
                "attn_proj": linear(blk["attn"]["c_proj"]),
                "ln_2": (up(blk["ln_2"]["g"]), up(blk["ln_2"]["b"])),
                "c_fc": linear(blk["mlp"]["c_fc"]),
                "mlp_proj": linear(blk["mlp"]["c_proj"]),
                "k": gpu.buffer(self.n_ctx * self.C * F32),     # (n_head, n_ctx, D)
                "v": gpu.buffer(self.n_ctx * self.C * F32),
            })

        # Work space, sized for the longest possible pass (a whole context of prompt).
        T, C = self.n_ctx, self.C
        self.ids = gpu.buffer(T * 4)
        self.x = gpu.buffer(T * C * F32)          # the residual stream
        self.h = gpu.buffer(T * C * F32)          # layer-norm output
        self.qkv = gpu.buffer(T * 3 * C * F32)
        self.att = gpu.buffer(T * C * F32)
        self.ff = gpu.buffer(T * 4 * C * F32)
        self.out = gpu.buffer(MAX_LOGIT_ROWS * self.n_vocab * F32)

    def reset(self):
        self.n_cached = 0

    def rollback(self, n_tokens):
        self.n_cached = min(self.n_cached, n_tokens)

    def logits(self, ids, all_logits=False):
        new = list(ids[self.n_cached:])
        M, pos0, C, gpu = len(new), self.n_cached, self.C, self.gpu
        if M == 0 or pos0 + M > self.n_ctx:
            raise ValueError(f"need 1 to {self.n_ctx - pos0} new tokens, got {M}")
        n_rows = M if all_logits else 1
        self.ids.numpy(np.int32)[:M] = new

        gpu.begin()
        ops.embed(gpu, self.ids, self.wte, self.wpe, self.x, M, C, pos0)
        for L in self.layers:
            ops.layer_norm(gpu, self.x, *L["ln_1"], self.h, M, C)
            ops.matmul(gpu, self.h, *L["c_attn"], self.qkv, M, C, 3 * C)
            ops.kv_write(gpu, self.qkv, L["k"], L["v"], M, C, self.D, pos0, self.n_ctx)
            ops.attention(gpu, self.qkv, L["k"], L["v"], self.att, M, C, self.D, pos0, self.n_ctx)
            ops.matmul(gpu, self.att, *L["attn_proj"], self.x, M, C, C, mode=2)
            ops.layer_norm(gpu, self.x, *L["ln_2"], self.h, M, C)
            ops.matmul(gpu, self.h, *L["c_fc"], self.ff, M, C, 4 * C, mode=1)
            ops.matmul(gpu, self.ff, *L["mlp_proj"], self.x, M, 4 * C, C, mode=2)
        # Only the rows whose logits are wanted go through the big output layer, at most
        # MAX_LOGIT_ROWS at a time (the output buffer's size). The first chunk shares the
        # batch with the rest of the pass; any further chunk is a small batch of its own.
        chunks = []
        self.last_gpu_seconds = 0.0
        for start in range(M - n_rows, M, MAX_LOGIT_ROWS):
            rows = min(MAX_LOGIT_ROWS, M - start)
            if chunks:
                gpu.begin()
            ops.layer_norm(gpu, (self.x, start * C * F32), *self.ln_f, self.h, rows, C)
            ops.matmul(gpu, self.h, self.wte, self.no_bias, self.out, rows, C, self.n_vocab)
            self.last_gpu_seconds += gpu.end()
            chunks.append(self.out.numpy(shape=(rows, self.n_vocab)).copy())

        self.n_cached = pos0 + M
        logits = np.concatenate(chunks)
        return logits if all_logits else logits[0]
