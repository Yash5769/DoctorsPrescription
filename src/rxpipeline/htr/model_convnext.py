"""
B2: ImageNet-pretrained ConvNeXt-Tiny backbone in place of B1's residual CNN; everything after the
backbone is B1's (column-wise max-pool over height, packed 3-layer BiLSTM, CTC with a CTC shortcut
head, per-sample sequence lengths). This makes B1 vs B2 a controlled backbone comparison.

Fixes relative to the earlier prescription model (rxpipeline/models/text_recognizer.py):
  - per-sample CTC input lengths (the old model gave every sample the padded batch length);
  - width stride selectable: 16 (torchvision as is) or 8 (the downsample conv before stage 3 uses
    stride (2, 1), so height still halves but width does not; its pretrained 2x2 kernel is kept);
  - input normalisation selectable: "imagenet" (mean/std of the pretrained weights) or "none";
  - all settings live in the run config saved in every checkpoint.

torchvision ConvNeXt-Tiny `features`: [0] stem 4x4/4, [1] stage 1, [2] downsample 2x2/2, [3] stage 2,
[4] downsample 2x2/2, [5] stage 3 (384 channels), [6] downsample, [7] stage 4. We keep [0]..[5].
"""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from rxpipeline.htr.model import B1Recognizer

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


@dataclass
class B2Config:
    vocab_size: int
    pretrained: bool = True
    width_stride: int = 8            # 8 or 16
    normalise: str = "imagenet"      # "imagenet" or "none"
    lstm_hidden: int = 256
    lstm_layers: int = 3
    dropout: float = 0.2
    shortcut: bool = True


class B2Recognizer(nn.Module):
    def __init__(self, cfg: B2Config):
        super().__init__()
        if cfg.width_stride not in (8, 16):
            raise ValueError("width_stride must be 8 or 16")
        if cfg.normalise not in ("imagenet", "none"):
            raise ValueError("normalise must be 'imagenet' or 'none'")
        self.cfg = cfg
        full = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if cfg.pretrained else None)
        self.backbone = full.features[:6]
        if cfg.width_stride == 8:
            conv = self.backbone[4][1]                     # Conv2d(192, 384, kernel 2, stride 2)
            assert isinstance(conv, nn.Conv2d) and conv.kernel_size == (2, 2)
            conv.stride = (2, 1)
        self.feat_dim = 384
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.rnn = nn.LSTM(self.feat_dim, cfg.lstm_hidden, num_layers=cfg.lstm_layers, bidirectional=True,
                           batch_first=True, dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0)
        self.classifier = nn.Linear(2 * cfg.lstm_hidden, cfg.vocab_size)
        self.shortcut_head = nn.Linear(self.feat_dim, cfg.vocab_size) if cfg.shortcut else None

    # B1's packed BiLSTM + classifier, reused unchanged
    encode_sequence = B1Recognizer.encode_sequence

    def backbone_parameters(self):
        return self.backbone.parameters()

    def head_parameters(self):
        ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        """Output frames for each unpadded width (exactly as the layers compute them)."""
        l = widths // 4                                   # stem: kernel 4, stride 4, no padding
        l = l // 2                                        # downsample before stage 2: kernel 2, stride 2
        l = l // 2 if self.cfg.width_stride == 16 else l - 1   # before stage 3: stride 2, or stride 1 (kernel 2)
        return l.clamp_min(1)

    def forward(self, x: torch.Tensor, widths: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: (B,1,H,W) in [-1,1] (our pipeline); widths: (B,) unpadded widths."""
        x = ((x + 1) / 2).expand(-1, 3, -1, -1)           # grey -> 3 channels in [0,1]
        if self.cfg.normalise == "imagenet":
            x = (x - self.mean) / self.std
        f = self.backbone(x)                              # (B,384,H',W')
        f = f.max(dim=2).values                           # column-wise max-pool over height
        seq = self.drop(f.permute(0, 2, 1))               # (B,T,C)
        lengths = self.output_lengths(widths.to(seq.device)).clamp_max(seq.shape[1])
        out = self.encode_sequence(seq, lengths)
        result = {"log_probs": out.log_softmax(-1).permute(1, 0, 2), "lengths": lengths}
        if self.shortcut_head is not None:
            result["short_log_probs"] = self.shortcut_head(seq).log_softmax(-1).permute(1, 0, 2)
        return result
