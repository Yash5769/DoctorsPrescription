import numpy as np
import pytest
import torch

from rxpipeline.htr import iam


def test_label_sources_differ_only_in_spacing(iam_tree):
    root, _ = iam_tree
    xml, tok = iam.read_labels(root, "xml"), iam.read_labels(root, "lines_txt")
    assert xml.keys() == tok.keys()
    assert xml["a01-000u-01"] == 'said "hello" , Mr.'          # double-escaped quotes decoded
    assert tok["b02-001-00"] == "on a mat ."                    # '|' becomes a space
    for k in xml:
        assert xml[k].replace(" ", "") == tok[k].replace(" ", "")


def test_unknown_label_source_rejected(iam_tree):
    with pytest.raises(ValueError):
        iam.read_labels(iam_tree[0], "csv")


def test_vocab_and_charset_check(iam_tree):
    root, splits = iam_tree
    labels = iam.read_labels(root, "xml")
    vocab = iam.build_vocab(["a01-000u-00", "a01-000x-00"], labels)  # leaves out some letters
    with pytest.raises(ValueError):
        iam.check_charset(["c03-002-00"], labels, vocab, "val")        # 'g', 'y' missing
    vocab = iam.build_vocab(iam.read_ids(splits / "train.txt"), labels)
    assert vocab.idx2char[0] == "<blank>" and vocab.blank_idx == 0
    assert vocab.decode_greedy(vocab.encode("the cat")) == "the cat"
    with pytest.raises(ValueError):
        iam.check_charset(["a01-000u-00"], {"a01-000u-00": "Ωmega"}, vocab, "test")


def test_ctc_steps_counts_repeats():
    assert iam.ctc_steps_needed("abc") == 3
    assert iam.ctc_steps_needed("aab") == 4 and iam.ctc_steps_needed("lool") == 5


def test_dataset_collate_and_cache(iam_tree, tmp_path):
    root, splits = iam_tree
    labels = iam.read_labels(root, "xml")
    ids = iam.read_ids(splits / "train.txt")[:4]
    vocab = iam.build_vocab(iam.read_ids(splits / "train.txt"), labels)
    kw = dict(ops=["stretch"], height=32, max_width=500, cache_dir=str(tmp_path / "cache"))
    ds = iam.IamLineDataset(root, ids, labels, vocab, **kw)
    assert len(ds) == 4 and all(im.shape[0] == 32 and im.shape[1] <= 500 for im in ds.images)
    ds2 = iam.IamLineDataset(root, ids, labels, vocab, **kw)  # second time: read from the cache
    assert all(np.array_equal(a, b) for a, b in zip(ds.images, ds2.images))
    assert (tmp_path / "cache").exists() and any((tmp_path / "cache").iterdir())

    batch = iam.collate([ds[i] for i in range(4)])
    wmax = max(ds.widths)
    assert batch["images"].shape == (4, 1, 32, wmax) and batch["images"].dtype == torch.uint8
    assert batch["widths"].tolist() == ds.widths
    for i, w in enumerate(ds.widths):  # right padding is white
        assert (batch["images"][i, 0, :, w:] == 255).all()
    assert batch["labels"].numel() == int(batch["label_lengths"].sum())


def test_model_input_range():
    x = iam.to_model_input(torch.tensor([[[[0, 255]]]], dtype=torch.uint8))
    assert x.flatten().tolist() == [-1.0, 1.0]
