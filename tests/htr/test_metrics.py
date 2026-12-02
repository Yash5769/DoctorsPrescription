from rxpipeline.eval.metrics import cer, corpus_cer_wer, wer


def test_cer_wer_known_values():
    assert cer("kitten", "sitting") == 3 / 7
    assert cer("abc", "abc") == 0.0 and cer("", "abc") == 1.0
    assert wer("the cat sat", "the cat sat down") == 0.25


def test_corpus_metric_is_micro_averaged():
    m = corpus_cer_wer(["ab", "xyzw"], ["ab", "xyz"])  # 1 edit over 5 reference characters
    assert abs(m["cer"] - 1 / 5) < 1e-12
