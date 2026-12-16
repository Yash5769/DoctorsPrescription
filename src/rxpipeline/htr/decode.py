"""
Decoding beyond greedy CTC (EXP-ENS1, EXP-LM1).

  ensemble_log_probs     average the frame probabilities of models with the same frame rate: log(mean_i P_i)
  CharNgramLM            character n-gram language model, Witten-Bell interpolation, trained on transcriptions
  prefix_beam_search     CTC prefix beam search; score = log P_ctc(prefix) + alpha * log P_lm(prefix) + beta * |prefix|
Inputs are numpy arrays of log-probabilities shaped (T, V) with the blank at index 0.
"""

import math
from collections import defaultdict
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import numpy as np

BOS, EOS = "\x02", "\x03"
NEG_INF = -1e30


def ensemble_log_probs(log_probs: Sequence[np.ndarray]) -> np.ndarray:
    stacked = np.stack([lp.astype(np.float64) for lp in log_probs])          # (M, T, V)
    m = stacked.max(axis=0)
    return m + np.log(np.exp(stacked - m).mean(axis=0))


class CharNgramLM:
    """P(c | h) with Witten-Bell interpolation down to a uniform distribution over the alphabet plus EOS."""

    def __init__(self, texts: Sequence[str], order: int = 6):
        self.order = order
        self.alphabet = sorted(set("".join(texts)))
        self.symbols = self.alphabet + [EOS]
        self.counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for t in texts:
            s = BOS * (order - 1) + t + EOS
            for i in range(order - 1, len(s)):
                c = s[i]
                for k in range(order):              # contexts of length 0 .. order-1
                    self.counts[s[i - k:i]][c] += 1
        self.totals = {h: sum(d.values()) for h, d in self.counts.items()}
        self.types = {h: len(d) for h, d in self.counts.items()}
        self._lp = lru_cache(maxsize=2_000_000)(self._logprob)

    def _prob(self, h: str, c: str) -> float:
        """Witten-Bell: P(c|h) = (C(h,c) + T(h) * P(c|h')) / (C(h) + T(h)), h' = h without its first character;
        the empty context backs off to the uniform distribution over the alphabet plus EOS."""
        lower = 1.0 / len(self.symbols) if h == "" else self._prob(h[1:], c)
        n = self.totals.get(h, 0)
        if n == 0:
            return lower
        t = self.types[h]
        return (self.counts[h].get(c, 0) + t * lower) / (n + t)

    def _logprob(self, h: str, c: str) -> float:
        return math.log(self._prob(h, c))

    def logprob(self, prefix: str, c: str) -> float:
        h = (BOS * (self.order - 1) + prefix)[-(self.order - 1):] if self.order > 1 else ""
        return self._lp(h, c)


def _lse(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b <= NEG_INF / 2:
        return a
    return a + math.log1p(math.exp(b - a))


def prefix_beam_search(log_probs: np.ndarray, idx2char: Sequence[str], lm: CharNgramLM = None,
                       alpha: float = 0.0, beta: float = 0.0, beam: int = 16, cand_threshold: float = 1e-3,
                       max_cands: int = 8) -> str:
    T, V = log_probs.shape
    lp = log_probs.astype(np.float64)
    # prefix -> (log p ending in blank, log p ending in non-blank, lm log-prob of prefix)
    beams: Dict[str, Tuple[float, float, float]] = {"": (0.0, NEG_INF, 0.0)}
    thr = math.log(cand_threshold)

    def total(p):
        pb, pnb, lmv = beams_score[p]
        return _lse(pb, pnb) + alpha * lmv + beta * len(p)

    for t in range(T):
        row = lp[t]
        order = np.argsort(-row)[:max_cands]
        cands = [int(k) for k in order if row[k] >= thr or k == order[0]]
        nxt: Dict[str, List[float]] = {}

        def add(p, pb=NEG_INF, pnb=NEG_INF, lmv=0.0):
            if p in nxt:
                e = nxt[p]
                e[0] = _lse(e[0], pb)
                e[1] = _lse(e[1], pnb)
            else:
                nxt[p] = [pb, pnb, lmv]

        for prefix, (pb, pnb, lmv) in beams.items():
            for k in cands:
                p = row[k]
                if k == 0:
                    add(prefix, pb=_lse(pb, pnb) + p, lmv=lmv)
                    continue
                c = idx2char[k]
                last = prefix[-1] if prefix else None
                new = prefix + c
                new_lm = lmv + (lm.logprob(prefix, c) if lm is not None and alpha != 0.0 else 0.0)
                if c == last:
                    add(prefix, pnb=pnb + p, lmv=lmv)          # repeated symbol without blank collapses
                    add(new, pnb=pb + p, lmv=new_lm)           # repeated symbol after a blank is a new character
                else:
                    add(new, pnb=_lse(pb, pnb) + p, lmv=new_lm)
        beams_score = {p: tuple(v) for p, v in nxt.items()}
        keep = sorted(beams_score, key=total, reverse=True)[:beam]
        beams = {p: beams_score[p] for p in keep}

    def final(p):
        pb, pnb, lmv = beams[p]
        end = lm.logprob(p, EOS) if lm is not None and alpha != 0.0 else 0.0
        return _lse(pb, pnb) + alpha * (lmv + end) + beta * len(p)

    return max(beams, key=final)
