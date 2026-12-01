"""
Character-level vocabulary for CTC-based word recognition.

Index 0 is reserved for the CTC blank token. Build once from the training
manifest and save alongside checkpoints so encode/decode stay consistent
between training and inference.
"""

import json
from pathlib import Path
from typing import List, Iterable


BLANK_TOKEN = "<blank>"


class CTCVocab:
    def __init__(self, characters: List[str]):
        # characters should NOT include the blank token — it's added here
        self.idx2char = [BLANK_TOKEN] + list(characters)
        self.char2idx = {c: i for i, c in enumerate(self.idx2char)}

    @property
    def blank_idx(self) -> int:
        return 0

    @property
    def size(self) -> int:
        return len(self.idx2char)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "CTCVocab":
        chars = sorted(set("".join(texts)))
        return cls(chars)

    def encode(self, text: str) -> List[int]:
        unknown = [c for c in text if c not in self.char2idx]
        if unknown:
            raise ValueError(
                f"Character(s) {set(unknown)} in '{text}' not in vocab. "
                f"Rebuild the vocab from the full manifest if this happens at training time."
            )
        return [self.char2idx[c] for c in text]

    def decode_greedy(self, ids: List[int]) -> str:
        """Standard CTC greedy decode: collapse repeats, then drop blanks."""
        collapsed = []
        prev = None
        for i in ids:
            if i != prev:
                collapsed.append(i)
            prev = i
        return "".join(self.idx2char[i] for i in collapsed if i != self.blank_idx)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"idx2char": self.idx2char}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "CTCVocab":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # idx2char[0] is the blank placeholder already; strip it before re-adding in __init__
        vocab = cls.__new__(cls)
        vocab.idx2char = data["idx2char"]
        vocab.char2idx = {c: i for i, c in enumerate(vocab.idx2char)}
        return vocab


def build_vocab_from_manifest(manifest_path: str) -> CTCVocab:
    texts = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            texts.append(rec["transcription"])
    return CTCVocab.from_texts(texts)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--out_path", required=True)
    args = parser.parse_args()

    vocab = build_vocab_from_manifest(args.manifest_path)
    vocab.save(args.out_path)
    print(f"Built vocab with {vocab.size} tokens (including blank) from {args.manifest_path}")
    print(f"Saved to {args.out_path}")