"""
Character Error Rate and Word Error Rate, both computed as
edit_distance / reference_length, averaged over a batch or dataset.
"""

from typing import List


def _levenshtein(a: List, b: List) -> int:
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr_row = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr_row[j] = min(
                prev_row[j] + 1,        # deletion
                curr_row[j - 1] + 1,    # insertion
                prev_row[j - 1] + cost, # substitution
            )
        prev_row = curr_row
    return prev_row[-1]


def cer(prediction: str, reference: str) -> float:
    if len(reference) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    return _levenshtein(list(prediction), list(reference)) / len(reference)


def wer(prediction: str, reference: str) -> float:
    pred_words = prediction.split()
    ref_words = reference.split()
    if len(ref_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    return _levenshtein(pred_words, ref_words) / len(ref_words)


def corpus_cer_wer(predictions: List[str], references: List[str]):
    """Micro-averaged over total edit distance / total reference length —
    more standard for reporting than averaging per-sample ratios."""
    assert len(predictions) == len(references)

    total_char_edits, total_chars = 0, 0
    total_word_edits, total_words = 0, 0

    for pred, ref in zip(predictions, references):
        total_char_edits += _levenshtein(list(pred), list(ref))
        total_chars += max(len(ref), 1)

        pred_w, ref_w = pred.split(), ref.split()
        total_word_edits += _levenshtein(pred_w, ref_w)
        total_words += max(len(ref_w), 1)

    return {
        "cer": total_char_edits / total_chars,
        "wer": total_word_edits / total_words,
    }