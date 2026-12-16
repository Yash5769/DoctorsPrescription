"""B2 (ConvNeXt backbone) tests; pretrained=False so nothing is downloaded."""
import pytest
import torch

from rxpipeline.htr.model_convnext import B2Config, B2Recognizer
from rxpipeline.htr.train import build_model


def small(**kw):
    cfg = dict(vocab_size=12, pretrained=False, lstm_hidden=16, lstm_layers=2, dropout=0.0)
    cfg.update(kw)
    return B2Recognizer(B2Config(**cfg)).eval()


@pytest.mark.parametrize("stride", [8, 16])
@pytest.mark.parametrize("width", [32, 63, 64, 100, 257, 1000, 1600])
def test_output_length_formula_matches_network(stride, width):
    m = small(width_stride=stride)
    with torch.no_grad():
        out = m(torch.zeros(1, 1, 64, width), torch.tensor([width]))
    assert out["log_probs"].shape[0] == int(m.output_lengths(torch.tensor([width]))[0])


def test_stride_8_doubles_frames_and_keeps_pretrained_kernel_shape():
    m8, m16 = small(width_stride=8), small(width_stride=16)
    w = torch.tensor([1600])
    assert int(m8.output_lengths(w)) == 199 and int(m16.output_lengths(w)) == 100
    conv = m8.backbone[4][1]
    assert conv.stride == (2, 1) and conv.kernel_size == (2, 2) and conv.weight.shape == (384, 192, 2, 2)


def test_shapes_lengths_and_normalisation():
    x = torch.randn(3, 1, 64, 200)
    w = torch.tensor([200, 150, 90])
    for norm in ("imagenet", "none"):
        m = small(normalise=norm)
        with torch.no_grad():
            out = m(x, w)
        t = out["log_probs"].shape[0]
        assert out["log_probs"].shape == (t, 3, 12) and out["short_log_probs"].shape == (t, 3, 12)
        assert out["lengths"].tolist() == m.output_lengths(w).tolist()
        assert torch.allclose(out["log_probs"].exp().sum(-1), torch.ones(t, 3), atol=1e-4)
    with pytest.raises(ValueError):
        small(normalise="other")


def test_padded_frames_never_influence_valid_frames():
    torch.manual_seed(0)
    m = small()
    seq = torch.randn(2, 20, m.feat_dim)
    lengths = torch.tensor([20, 9])
    a = m.encode_sequence(seq, lengths)
    seq2 = seq.clone()
    seq2[1, 9:] = torch.randn(11, m.feat_dim) * 100
    assert torch.allclose(a, m.encode_sequence(seq2, lengths), atol=1e-6)


def test_parameter_groups_split_backbone_from_head():
    m = small().train()
    bb, head = list(m.backbone_parameters()), m.head_parameters()
    assert len(bb) > 0 and len(head) > 0
    assert len(bb) + len(head) == len(list(m.parameters()))
    out = m(torch.randn(2, 1, 64, 128), torch.tensor([128, 100]))
    (out["log_probs"].sum() + out["short_log_probs"].sum()).backward()
    assert all(p.grad is not None for p in m.parameters())


def test_build_model_dispatch():
    base = {"lstm_hidden": 16, "lstm_layers": 2, "dropout": 0.0, "shortcut_weight": 0.1}
    m = build_model({"model": {**base, "type": "b2_convnext", "pretrained": False, "width_stride": 8,
                               "normalise": "imagenet"}}, 12)
    assert isinstance(m, B2Recognizer)
    b1 = build_model({"model": {**base, "stem_channels": 8, "stages": [[1, 16], [1, 32]]}}, 12)
    assert type(b1).__name__ == "B1Recognizer"
    with pytest.raises(SystemExit):
        build_model({"model": {**base, "type": "nope"}}, 12)
