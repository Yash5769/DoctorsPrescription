"""
ConvNeXt + BiLSTM + CTC word recognizer (Stage 2 of the roadmap: medical
domain adaptation). The BiLSTM adds sequence context on top of the CNN's
local features, which the original CRNN literature shows helps CTC
alignment quality — worth keeping even though later stages replace/extend
this with the GCN and RoBERTa components.
"""

import torch
import torch.nn as nn

from rxpipeline.models.convnext_backbone import ConvNeXtSequenceBackbone


class ConvNeXtCTCRecognizer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pretrained_backbone: bool = True,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
    ):
        super().__init__()
        self.backbone = ConvNeXtSequenceBackbone(pretrained=pretrained_backbone)

        self.rnn = nn.LSTM(
            input_size=self.backbone.out_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
        )
        self.classifier = nn.Linear(lstm_hidden * 2, vocab_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        images: (B, 3, H, W)
        returns log_probs: (T, B, vocab_size) — the shape nn.CTCLoss expects
        """
        seq = self.backbone(images)          # (B, T, C)
        seq, _ = self.rnn(seq)               # (B, T, 2*lstm_hidden)
        logits = self.classifier(seq)        # (B, T, vocab_size)
        log_probs = logits.log_softmax(dim=-1)
        return log_probs.permute(1, 0, 2)    # (T, B, vocab_size)

    def input_lengths_for_batch(self, images: torch.Tensor) -> torch.Tensor:
        """CTC needs each sample's true (unpadded) time-step count. Since
        every image in a batch is padded to the same width but the backbone
        stride is fixed, all samples share the same T here — this returns
        a tensor of that constant T repeated per sample."""
        with torch.no_grad():
            t = self.backbone(images[:1]).shape[1]
        return torch.full((images.shape[0],), t, dtype=torch.long)