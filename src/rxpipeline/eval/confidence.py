"""
Confidence scores for CTC recognisers and selective-prediction metrics (EXP-C001).

Confidence scores (from one sample's log-probabilities, shape (T, V), blank index 0):
  greedy_with_confidence  greedy text, one confidence per emitted character (the highest
                          probability among the frames of that character's run), and the
                          geometric mean of the per-frame maximum probability
  ctc_sequence_logprob    log P(text | image), summed over all CTC alignments
  split_words             words of the decoded text with their character confidences

Selective-prediction metrics (inputs: confidence per item, error per item in [0, 1]):
  risk_coverage           items sorted by decreasing confidence -> cumulative risk per coverage
  aurc, oracle_aurc       area under the risk-coverage curve (mean of the cumulative risks)
  coverage_at_risk        largest coverage reachable by a threshold with risk <= r
  threshold_for_risk      that threshold, to apply to other data
  ece                     expected calibration error, equal-width bins
Ties in confidence are kept together: a threshold accepts all items with confidence >= tau.
"""

from typing import List, Sequence, Tuple

import torch


def greedy_with_confidence(log_probs: torch.Tensor, idx2char: Sequence[str], blank: int = 0):
    probs = log_probs.float().exp()
    maxp, ids = probs.max(-1)
    maxp, ids = maxp.tolist(), ids.tolist()
    chars, confs, prev = [], [], None
    for p, i in zip(maxp, ids):
        if i != prev:
            if i != blank:
                chars.append(idx2char[i])
                confs.append(p)
        elif i != blank:
            confs[-1] = max(confs[-1], p)
        prev = i
    frame_geo = float(log_probs.float().max(-1).values.mean().exp()) if len(maxp) else 0.0
    return "".join(chars), confs, frame_geo


def ctc_sequence_logprob(log_probs: torch.Tensor, target_ids: List[int], blank: int = 0) -> float:
    """log P(target | input) under CTC; -inf if the target cannot be aligned in T frames."""
    lp = log_probs.float().unsqueeze(1).cpu()                     # (T, 1, V)
    tgt = torch.tensor([target_ids], dtype=torch.long)
    nll = torch.nn.functional.ctc_loss(lp, tgt, torch.tensor([lp.shape[0]]), torch.tensor([len(target_ids)]),
                                       blank=blank, reduction="sum", zero_infinity=False)
    return -float(nll)


def split_words(text: str, confs: List[float]) -> List[Tuple[str, List[float]]]:
    words, cur, cc = [], [], []
    for ch, c in zip(text, confs):
        if ch == " ":
            if cur:
                words.append(("".join(cur), cc))
            cur, cc = [], []
        else:
            cur.append(ch)
            cc.append(c)
    if cur:
        words.append(("".join(cur), cc))
    return words


def hyp_word_correct(ref_words: List[str], hyp_words: List[str]) -> List[bool]:
    """For each hypothesis word: True if a minimum-edit alignment matches it to an identical reference word."""
    n, m = len(ref_words), len(hyp_words)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (ref_words[i - 1] != hyp_words[j - 1]))
    ok = [False] * m
    i, j = n, m
    while i > 0 and j > 0:
        if d[i][j] == d[i - 1][j - 1] + (ref_words[i - 1] != hyp_words[j - 1]):
            ok[j - 1] = ref_words[i - 1] == hyp_words[j - 1]
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return ok


def _groups(conf: Sequence[float], err: Sequence[float]):
    """Items in decreasing confidence, grouped by equal confidence: list of (tau, n_items, sum_err)."""
    order = sorted(range(len(conf)), key=lambda k: -conf[k])
    out = []
    for k in order:
        if out and out[-1][0] == conf[k]:
            t, n, e = out[-1]
            out[-1] = (t, n + 1, e + err[k])
        else:
            out.append((conf[k], 1, err[k]))
    return out


def risk_coverage(conf, err):
    """Points (coverage, risk, tau) at every threshold, from the most to the least confident."""
    pts, n, e, total = [], 0, 0.0, len(conf)
    for tau, gn, ge in _groups(conf, err):
        n += gn
        e += ge
        pts.append((n / total, e / n, tau))
    return pts


def aurc(conf, err) -> float:
    order = sorted(range(len(conf)), key=lambda k: -conf[k])
    s, cum = 0.0, 0.0
    for r, k in enumerate(order, 1):
        cum += err[k]
        s += cum / r
    return s / len(conf)


def oracle_aurc(err) -> float:
    return aurc([-e for e in err], err)


def threshold_for_risk(conf, err, r: float):
    """(tau, coverage) of the largest coverage with cumulative risk <= r; (inf, 0.0) if none."""
    best = (float("inf"), 0.0)
    for cov, risk, tau in risk_coverage(conf, err):
        if risk <= r + 1e-12:
            best = (tau, cov)
    return best


def coverage_at_risk(conf, err, r: float) -> float:
    return threshold_for_risk(conf, err, r)[1]


def apply_threshold(conf, err, tau: float):
    acc = [e for c, e in zip(conf, err) if c >= tau]
    return (len(acc) / len(conf), (sum(acc) / len(acc)) if acc else 0.0)


def apply_temperature(log_probs: torch.Tensor, t: float) -> torch.Tensor:
    """Temperature scaling on stored log-probabilities: log_softmax(lp / T) equals
    log_softmax(logits / T), since lp differs from the logits by a per-frame constant."""
    return torch.log_softmax(log_probs.float() / t, dim=-1)


_EPS = 1e-6


def _clip(p):
    return min(max(p, _EPS), 1 - _EPS)


def log_loss(prob, correct) -> float:
    import math
    return -sum(math.log(_clip(p)) if y else math.log(1 - _clip(p)) for p, y in zip(prob, correct)) / len(prob)


def brier(prob, correct) -> float:
    return sum((p - float(y)) ** 2 for p, y in zip(prob, correct)) / len(prob)


def fit_platt(score, correct, steps: int = 500):
    """Logistic regression of correctness on logit(score); returns (a, b)."""
    import math
    x = torch.tensor([math.log(_clip(s) / (1 - _clip(s))) for s in score], dtype=torch.float64)
    y = torch.tensor([float(c) for c in correct], dtype=torch.float64)
    w = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(w[0] * x + w[1], y)
        loss.backward()
        return loss

    opt.step(closure)
    a, b = w.detach().tolist()
    return a, b


def apply_platt(score, ab):
    import math
    a, b = ab
    return [1 / (1 + math.exp(-(a * math.log(_clip(s) / (1 - _clip(s))) + b))) for s in score]


def label_free_threshold(prob, r: float):
    """Largest coverage (by threshold) whose predicted risk mean(1 - p) over accepted items is <= r.
    Uses no labels. Returns (tau, coverage); (inf, 0.0) if no threshold qualifies."""
    return threshold_for_risk(prob, [1 - p for p in prob], r)


def ece(conf, correct, bins: int = 15) -> float:
    n = len(conf)
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [k for k in range(n) if (lo < conf[k] <= hi) or (b == 0 and conf[k] == 0.0)]
        if idx:
            acc = sum(correct[k] for k in idx) / len(idx)
            avg = sum(conf[k] for k in idx) / len(idx)
            tot += len(idx) / n * abs(acc - avg)
    return tot
