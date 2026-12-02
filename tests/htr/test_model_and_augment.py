import pytest
import torch

from rxpipeline.htr.augment import AugmentConfig, augment_batch
from rxpipeline.htr.model import B1Config, B1Recognizer, count_parameters


def small_model(**kw):
    cfg = dict(vocab_size=12, stem_channels=8, stages=((1, 16), (1, 32)), lstm_hidden=16, lstm_layers=2, dropout=0.0)
    cfg.update(kw)
    return B1Recognizer(B1Config(**cfg))


@pytest.mark.parametrize("width", [16, 63, 64, 100, 257, 1000])
def test_output_length_formula_matches_network(width):
    m = small_model().eval()
    out = m(torch.zeros(1, 1, 64, width), torch.tensor([width]))
    assert out["log_probs"].shape[0] == int(m.output_lengths(torch.tensor([width]))[0])


def test_forward_shapes_and_log_probs():
    m = small_model().eval()
    x = torch.randn(3, 1, 64, 200)
    out = m(x, torch.tensor([200, 150, 90]))
    t = out["log_probs"].shape[0]
    assert out["log_probs"].shape == (t, 3, 12) and out["short_log_probs"].shape == (t, 3, 12)
    assert torch.allclose(out["log_probs"].exp().sum(-1), torch.ones(t, 3), atol=1e-4)
    assert out["lengths"].tolist() == m.output_lengths(torch.tensor([200, 150, 90])).tolist()


def test_shortcut_can_be_disabled():
    out = small_model(shortcut=False).eval()(torch.zeros(1, 1, 64, 100), torch.tensor([100]))
    assert "short_log_probs" not in out


def test_padded_frames_never_influence_valid_frames():
    """The recurrent part must ignore padding: garbage in padded frames changes nothing."""
    torch.manual_seed(0)
    m = small_model().eval()
    seq = torch.randn(2, 20, m.feat_dim)
    lengths = torch.tensor([20, 9])
    a = m.encode_sequence(seq, lengths)
    seq2 = seq.clone()
    seq2[1, 9:] = torch.randn(11, m.feat_dim) * 100
    b = m.encode_sequence(seq2, lengths)
    assert torch.allclose(a, b, atol=1e-6)
    alone = m.encode_sequence(seq[1:2, :9], torch.tensor([9]))
    assert torch.allclose(alone[0], a[1, :9], atol=1e-5)  # same as running the short sample alone


def test_gradients_reach_every_parameter():
    m = small_model()
    out = m(torch.randn(2, 1, 64, 128), torch.tensor([128, 100]))
    (out["log_probs"].sum() + out["short_log_probs"].sum()).backward()
    assert all(p.grad is not None for p in m.parameters())
    assert count_parameters(m) > 0


def test_augment_shape_range_and_padding():
    x = torch.ones(4, 1, 32, 80)
    x[:, :, 10:20, 5:30] = 0.1
    y = augment_batch(x, torch.Generator().manual_seed(0), AugmentConfig())
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert y[:, :, :, -5:].mean() > 0.9  # the white margin stays white


def test_augment_is_seeded():
    x = torch.rand(3, 1, 32, 64)
    a = augment_batch(x, torch.Generator().manual_seed(5), AugmentConfig())
    b = augment_batch(x, torch.Generator().manual_seed(5), AugmentConfig())
    c = augment_batch(x, torch.Generator().manual_seed(6), AugmentConfig())
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_augment_identity_when_disabled():
    x = torch.rand(2, 1, 32, 64)
    y = augment_batch(x, torch.Generator().manual_seed(0), AugmentConfig(p=0.0, morph=0.0))
    assert torch.allclose(x, y, atol=1e-4)
