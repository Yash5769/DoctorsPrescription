"""
ConvNeXt backbone for sequence feature extraction, truncated after Stage 3
(stride 16) instead of the full network (stride 32).

Why: full ConvNeXt-Tiny downsamples width by 32x. For CTC on short word
images, that leaves too few time-steps to resolve individual characters
(a 512px-wide image would collapse to just 16 time-steps). Cutting after
Stage 3 keeps stride at 16, doubling the temporal resolution, at the cost
of using less of the pretrained network's capacity.

torchvision's ConvNeXt.features is a Sequential of 8 blocks:
  [0] stem (stride 4)      [1] stage1 (stride 1)
  [2] downsample (stride 2)[3] stage2 (stride 1)
  [4] downsample (stride 2)[5] stage3 (stride 1)   <- cut here, stride=16
  [6] downsample (stride 2)[7] stage4 (stride 1)   <- stride=32

This indexing is based on the current torchvision ConvNeXt implementation.
If a torchvision version changes this structure, `_sanity_check_stride()`
will catch it — it's called automatically on construction if `verify=True`.
"""

import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights


class ConvNeXtSequenceBackbone(nn.Module):
    STAGE3_OUT_CHANNELS = 384  # ConvNeXt-Tiny's channel width after stage 3

    def __init__(self, pretrained: bool = True, cutoff_index: int = 6, verify: bool = True):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        full_model = convnext_tiny(weights=weights)

        # features[:cutoff_index] keeps indices 0..cutoff_index-1, i.e. up to
        # and including stage3 (index 5) when cutoff_index=6
        self.features = full_model.features[:cutoff_index]
        self.out_channels = self.STAGE3_OUT_CHANNELS

        if verify:
            self._sanity_check_stride()

    def _sanity_check_stride(self, expected_stride: int = 16):
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 512)
            out = self.features(dummy)
            actual_stride = dummy.shape[-1] // out.shape[-1]
            actual_channels = out.shape[1]
        assert actual_stride == expected_stride, (
            f"Expected width stride {expected_stride}, got {actual_stride}. "
            f"torchvision's ConvNeXt.features structure may have changed — "
            f"re-check the cutoff_index in convnext_backbone.py."
        )
        assert actual_channels == self.out_channels, (
            f"Expected {self.out_channels} channels after cutoff, got {actual_channels}. "
            f"Update STAGE3_OUT_CHANNELS to match."
        )
        self.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, H, W) -> returns (B, T, C) sequence, where T is the
        downsampled width and C = out_channels. Height is average-pooled
        to 1 since word images don't need vertical spatial resolution once
        features are extracted.
        """
        feat_map = self.features(x)              # (B, C, H', W')
        feat_map = feat_map.mean(dim=2)           # (B, C, W') — collapse height
        seq = feat_map.permute(0, 2, 1)           # (B, W', C) = (B, T, C)
        return seq