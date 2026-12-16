import math

import numpy as np

from rxpipeline.htr.decode import EOS, CharNgramLM, ensemble_log_probs, prefix_beam_search

IDX = ["<b>", "a", "b", " "]


def lp(rows):
    return np.log(np.clip(np.array(rows, dtype=np.float64), 1e-12, None))


def test_lm_is_a_distribution_in_every_context():
    lm = CharNgramLM(["ab ab", "ba", "aab b"], order=4)
    for prefix in ["", "a", "ab", "ab a", "zz"]:
        total = sum(math.exp(lm.logprob(prefix, c)) for c in lm.symbols)
        assert abs(total - 1.0) < 1e-9
    # seen continuation more likely than unseen
    assert lm.logprob("a", "b") > lm.logprob("a", " ")
    assert lm.logprob("ab", EOS) > math.log(1e-6)


def test_beam_without_lm_matches_greedy_on_peaked_input():
    rows = [[0.05, 0.9, 0.03, 0.02], [0.9, 0.05, 0.03, 0.02], [0.05, 0.9, 0.03, 0.02],
            [0.05, 0.05, 0.85, 0.05], [0.05, 0.05, 0.05, 0.85], [0.05, 0.05, 0.85, 0.05]]
    assert prefix_beam_search(lp(rows), IDX, beam=8) == "aab b"


def test_repeated_characters_need_a_blank():
    rows = [[0.01, 0.97, 0.01, 0.01], [0.01, 0.97, 0.01, 0.01]]
    assert prefix_beam_search(lp(rows), IDX) == "a"
    rows2 = [[0.01, 0.97, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01], [0.01, 0.97, 0.01, 0.01]]
    assert prefix_beam_search(lp(rows2), IDX) == "aa"


def test_lm_can_change_an_ambiguous_reading():
    lm = CharNgramLM(["ab"] * 50, order=3)
    rows = [[0.02, 0.96, 0.01, 0.01], [0.02, 0.01, 0.48, 0.49]]       # second char: 'b' vs ' ' almost tied
    assert prefix_beam_search(lp(rows), IDX) == "a "
    assert prefix_beam_search(lp(rows), IDX, lm=lm, alpha=1.0) == "ab"


def test_ensemble_of_identical_models_is_unchanged_and_normalised():
    x = lp([[0.1, 0.7, 0.1, 0.1], [0.6, 0.2, 0.1, 0.1]])
    assert np.allclose(ensemble_log_probs([x, x, x]), x)
    y = lp([[0.4, 0.4, 0.1, 0.1], [0.2, 0.6, 0.1, 0.1]])
    e = ensemble_log_probs([x, y])
    assert np.allclose(np.exp(e).sum(-1), 1.0)
    assert np.allclose(np.exp(e), (np.exp(x) + np.exp(y)) / 2)
