"""
B1: residual CNN + bidirectional LSTM + CTC with a CTC shortcut (baseline 1).

Follows the design choices reported by Retsinas et al. (arXiv 2404.11339): column-wise
max-pooling to turn the feature map into a sequence, and an auxiliary CTC loss on the
pooled CNN features during training. Differences from our earlier ConvNeXt model:
sequence lengths are per sample (padding is not counted as text), and the recurrent
layers are run on packed sequences so padded columns do not influence the output.

Width stride is 8 (stem 2, two 2x2 max-pools), height stride 16, so a height-64
image gives 4 rows that are max-pooled away.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.short = None
        if cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + (x if self.short is None else self.short(x)))


@dataclass
class B1Config:
    vocab_size: int
    stem_channels: int = 32
    # list of (num_blocks, channels); a 2x2 max-pool follows every stage except the last
    stages: Tuple[Tuple[int, int], ...] = ((2, 64), (3, 128), (2, 256))
    lstm_hidden: int = 256
    lstm_layers: int = 3
    dropout: float = 0.2
    shortcut: bool = True


class B1Recognizer(nn.Module):
    def __init__(self, cfg: B1Config):
        super().__init__()
        self.cfg = cfg
        # stem: 7x7, stride 4 in height and 2 in width
        self.stem = nn.Sequential(
            nn.Conv2d(1, cfg.stem_channels, 7, stride=(4, 2), padding=3, bias=False),
            nn.BatchNorm2d(cfg.stem_channels),
            nn.ReLU(inplace=True),
        )
        layers: List[nn.Module] = []
        cin = cfg.stem_channels
        for si, (blocks, cout) in enumerate(cfg.stages):
            for _ in range(blocks):
                layers.append(BasicBlock(cin, cout))
                cin = cout
            if si < len(cfg.stages) - 1:
                layers.append(nn.MaxPool2d(2, 2))
        self.cnn = nn.Sequential(*layers)
        self.num_pools = len(cfg.stages) - 1
        self.feat_dim = cin
        self.drop = nn.Dropout(cfg.dropout)
        self.rnn = nn.LSTM(
            cin, cfg.lstm_hidden, num_layers=cfg.lstm_layers, bidirectional=True, batch_first=True,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(2 * cfg.lstm_hidden, cfg.vocab_size)
        self.shortcut_head = nn.Linear(cin, cfg.vocab_size) if cfg.shortcut else None

    @property
    def width_stride(self) -> int:
        return 2 * (2 ** self.num_pools)

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        """Number of output frames for each unpadded image width (matches the layers exactly)."""
        l = (widths + 1) // 2                      # stem conv 7x7, stride 2, padding 3: ceil(w / 2)
        for _ in range(self.num_pools):
            l = l // 2                             # 2x2 max-pool floors
        return l.clamp_min(1)

    def encode_sequence(self, seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """BiLSTM over valid frames only (packed), then the classifier. Returns logits (B,T,V);
        padded frames come out as zeros before the classifier and never influence valid ones."""
        t = seq.shape[1]
        packed = pack_padded_sequence(seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=t)
        return self.classifier(self.drop(out))

    def forward(self, x: torch.Tensor, widths: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x: (B,1,H,W) in [-1,1]; widths: (B,) unpadded widths.
        Returns log-probabilities shaped (T,B,V) as nn.CTCLoss expects, and per-sample lengths.
        """
        f = self.cnn(self.stem(x))                 # (B,C,H',W')
        f = f.max(dim=2).values                    # column-wise max-pool over height -> (B,C,W')
        seq = self.drop(f.permute(0, 2, 1))        # (B,T,C)
        lengths = self.output_lengths(widths.to(seq.device)).clamp_max(seq.shape[1])
        out = self.encode_sequence(seq, lengths)
        result = {"log_probs": out.log_softmax(-1).permute(1, 0, 2), "lengths": lengths}
        if self.shortcut_head is not None:
            result["short_log_probs"] = self.shortcut_head(seq).log_softmax(-1).permute(1, 0, 2)
        return result


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
