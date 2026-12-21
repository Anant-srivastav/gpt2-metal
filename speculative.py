"""
Speculative decoding (Leviathan et al. 2023; Chen et al. 2023).

Decoding one token with a big model costs about as much as checking several tokens with it:
either way, every weight has to be read from memory once. So a small DRAFT model guesses
the next k tokens one by one (cheap), then the big TARGET model scores all k guesses in a
single forward pass, and keeps the longest run of guesses it agrees with.

Each round:
  1. The draft proposes d_1 .. d_k, remembering its probabilities p_j.
  2. The target runs once over the k guesses, giving its own probabilities q_j for each
     position, plus q_{k+1} for the position after the last guess.
  3. Going left to right, guess d_j is accepted with probability min(1, q_j(d_j) / p_j(d_j)).
     At the first rejection, a replacement is drawn from max(0, q_j - p_j), normalised,
     and the round ends. If all k are accepted, one bonus token is drawn from q_{k+1}.

This acceptance rule makes the output follow EXACTLY the target model's distribution, so
the speed-up costs nothing in quality. With greedy decoding (temperature 0) it reduces to:
accept while the draft's guess equals the target's argmax, so the output is identical,
token for token, to decoding with the target alone.

After each round, the keys and values that both models computed for rejected guesses are
simply forgotten: rolling back means lowering n_cached.

The speculative_generate function is copied unchanged from llm-serving-engine
(its paged-cache wrapper was removed). target and draft can be any objects with
logits(ids, all_logits), rollback(n), reset() and n_ctx, here metal.gpt2_gpu.GPUGPT2.
"""

import numpy as np

from gpt2.generate import top_k_filter, top_p_filter
from gpt2.model import softmax


def probs(logits, temperature, top_k=None, top_p=None):
    """The distribution that sampling would draw from. Temperature 0 gives a one-hot vector."""
    if temperature == 0:
        p = np.zeros(len(logits))
        p[np.argmax(logits)] = 1.0
        return p
    logits = np.asarray(logits, dtype=np.float64) / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    return softmax(logits)


def _draw(p, rng):
    return int(rng.choice(len(p), p=p / p.sum()))


def speculative_generate(prompt_ids, target, draft, n_new, k=4, temperature=0.0,
                         top_k=None, top_p=None, rng=None, eos_id=None):
    """
    Generates up to n_new tokens. target and draft are models (see the module docstring)
    that share a tokenizer. draft=None or k=0 gives plain decoding with the target, through
    the same code, which makes a fair baseline.

    Returns (new token ids, stats). stats["accepted"] / stats["proposed"] is the acceptance rate.
    """
    rng = rng if rng is not None else np.random.default_rng()
    if len(prompt_ids) + n_new > target.n_ctx:
        raise ValueError("prompt + n_new exceeds the target's context")
    greedy = temperature == 0
    target.reset()
    if draft is not None:
        draft.reset()
    stats = {"rounds": 0, "proposed": 0, "accepted": 0}
    out = []

    while len(out) < n_new:
        ids = list(prompt_ids) + out
        # Never propose more than can be kept: a round adds at most kk + 1 tokens.
        kk = 0 if draft is None else min(k, n_new - len(out) - 1)

        # 1. The draft guesses kk tokens, one forward pass each.
        guesses, p_draft = [], []
        for _ in range(kk):
            row = draft.logits(ids + guesses)
            if greedy:
                guesses.append(int(np.argmax(row)))
            else:
                p = probs(row, temperature, top_k, top_p)
                p_draft.append(p)
                guesses.append(_draw(p, rng))

        # 2. The target scores the last real token and every guess in ONE forward pass.
        rows = target.logits(ids + guesses, all_logits=True)[-(kk + 1):]

        # 3. Accept guesses left to right; replace the first rejected one.
        n_accepted = 0
        for j, guess in enumerate(guesses):
            if greedy:
                best = int(np.argmax(rows[j]))
                if best != guess:
                    out.append(best)
                    break
            else:
                q, p = probs(rows[j], temperature, top_k, top_p), p_draft[j]
                if rng.random() >= min(1.0, q[guess] / p[guess]):
                    out.append(_draw(np.maximum(q - p, 0.0), rng))
                    break
            out.append(guess)
            n_accepted += 1
        else:
            # Every guess was accepted: the target's last row gives a bonus token for free.
            last = rows[kk]
            out.append(int(np.argmax(last)) if greedy
                       else _draw(probs(last, temperature, top_k, top_p), rng))

        stats["rounds"] += 1
        stats["proposed"] += kk
        stats["accepted"] += n_accepted

        # 4. Roll back the keys and values of rejected guesses. The newest token is never
        #    cached yet: it is fed in at the start of the next round.
        n_valid = len(ids) + n_accepted
        target.rollback(n_valid)
        if draft is not None:
            draft.rollback(n_valid)

        if eos_id is not None and eos_id in out:
            del out[out.index(eos_id) + 1:]
            break
    return out[:n_new], stats
