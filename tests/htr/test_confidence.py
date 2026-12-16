import math

import torch

from rxpipeline.eval import confidence as C
from rxpipeline.preprocessing.vocab import CTCVocab


def _lp(rows):
    """rows: per-frame probability lists -> log-probabilities (T, V)."""
    return torch.tensor(rows, dtype=torch.float32).clamp_min(1e-9).log()


def test_greedy_matches_vocab_decode_and_confidences():
    vocab = CTCVocab(["a", "b", " "])
    # frames: a a blank a b b ' ' b
    frames = [[0.1, 0.8, 0.05, 0.05], [0.1, 0.6, 0.2, 0.1], [0.9, 0.05, 0.05, 0.0],
              [0.2, 0.7, 0.1, 0.0], [0.1, 0.1, 0.5, 0.3], [0.0, 0.1, 0.9, 0.0],
              [0.1, 0.0, 0.1, 0.8], [0.3, 0.0, 0.6, 0.1]]
    lp = _lp(frames)
    text, confs, geo = C.greedy_with_confidence(lp, vocab.idx2char)
    assert text == vocab.decode_greedy(lp.argmax(-1).tolist()) == "aab b"
    assert [round(c, 2) for c in confs] == [0.8, 0.7, 0.9, 0.8, 0.6]
    expected_geo = math.exp(sum(math.log(max(f)) for f in frames) / len(frames))
    assert abs(geo - expected_geo) < 1e-5


def test_ctc_logprob_of_certain_path_is_zero_and_impossible_is_minus_inf():
    lp = _lp([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert abs(C.ctc_sequence_logprob(lp, [1, 2])) < 1e-4
    assert C.ctc_sequence_logprob(lp[:1], [1, 2]) == float("-inf")


def test_split_words_and_word_correctness():
    words = C.split_words("ab  cd", [0.9, 0.8, 0.5, 0.5, 0.7, 0.6])
    assert words == [("ab", [0.9, 0.8]), ("cd", [0.7, 0.6])]
    assert C.hyp_word_correct(["the", "cat", "sat"], ["the", "cot", "sat", "x"]) == [True, False, True, False]


def test_selective_metrics():
    conf = [0.9, 0.8, 0.7, 0.6]
    err = [0, 0, 1, 1]
    assert C.aurc(conf, err) == (0 + 0 + 1 / 3 + 2 / 4) / 4
    assert C.oracle_aurc(err) == C.aurc(conf, err)          # already perfectly ordered
    assert C.coverage_at_risk(conf, err, 0.0) == 0.5
    assert C.threshold_for_risk(conf, err, 0.0) == (0.8, 0.5)
    assert C.apply_threshold(conf, err, 0.8) == (0.5, 0.0)
    # ties are accepted together
    assert C.coverage_at_risk([0.9, 0.9], [0, 1], 0.0) == 0.0
    assert abs(C.ece([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0])) < 1e-12


def test_temperature_keeps_argmax_and_softens():
    lp = _lp([[0.1, 0.7, 0.2], [0.6, 0.3, 0.1]])
    hot = C.apply_temperature(lp, 2.0)
    assert torch.equal(hot.argmax(-1), lp.argmax(-1))
    assert torch.all(hot.max(-1).values < lp.max(-1).values)
    assert torch.allclose(hot.exp().sum(-1), torch.ones(2))
    assert torch.allclose(C.apply_temperature(lp, 1.0), lp, atol=1e-6)


def test_platt_corrects_overconfidence_and_label_free_threshold():
    # scores of 0.9 that are right only half the time; scores of 0.2 that are never right
    score = [0.9] * 100 + [0.2] * 100
    correct = [1, 0] * 50 + [0] * 100
    cal = C.apply_platt(score, C.fit_platt(score, correct))
    assert abs(cal[0] - 0.5) < 0.02 and cal[-1] < 0.02
    assert C.ece(cal, correct) < C.ece(score, correct)
    assert C.log_loss(cal, correct) < C.log_loss(score, correct)
    assert C.brier([1.0, 0.0], [1, 0]) == 0.0
    # predicted risk mean(1 - p): accepting only the 0.95 item gives 0.05
    assert C.label_free_threshold([0.95, 0.5], 0.05) == (0.95, 0.5)
