"""
Batched, seedable image augmentation on the training device.

Operates on float images in [0, 1] (white paper = 1). Geometric changes are mild
affine maps (rotation, horizontal shear/slant, vertical scale); photometric ones
are brightness, contrast and gamma; plus stroke-thickness changes by 3x3
dilation or erosion. Heavy distortions are avoided because they can change which
character a stroke looks like.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AugmentConfig:
    p: float = 0.5                 # probability applied to each sample, per family
    rotate_deg: float = 1.0
    shear: float = 0.3             # horizontal shear (tangent), slant change
    scale_y: tuple = (0.9, 1.1)
    brightness: float = 0.15
    contrast: tuple = (0.8, 1.2)
    gamma: tuple = (0.8, 1.2)
    morph: float = 0.25            # probability of dilation, and the same for erosion


def _uniform(gen, shape, lo, hi, device):
    return lo + (hi - lo) * torch.rand(shape, generator=gen, device=device)


def augment_batch(x: torch.Tensor, gen: torch.Generator, cfg: AugmentConfig) -> torch.Tensor:
    """x: (B,1,H,W) float in [0,1]. Returns a new tensor of the same shape."""
    b, _, h, w = x.shape
    dev = x.device

    # --- geometric: pixel-space matrix A mapped to normalised grid coordinates
    apply = (torch.rand(b, generator=gen, device=dev) < cfg.p).float()
    ang = _uniform(gen, (b,), -cfg.rotate_deg, cfg.rotate_deg, dev) * math.pi / 180.0 * apply
    shear = _uniform(gen, (b,), -cfg.shear, cfg.shear, dev) * apply
    sy = 1.0 + (_uniform(gen, (b,), cfg.scale_y[0], cfg.scale_y[1], dev) - 1.0) * apply
    cos, sin = torch.cos(ang), torch.sin(ang)
    a = torch.zeros(b, 2, 2, device=dev)
    a[:, 0, 0] = cos
    a[:, 0, 1] = -sin + shear
    a[:, 1, 0] = sin
    a[:, 1, 1] = cos * sy
    d = torch.tensor([w / 2.0, h / 2.0], device=dev)
    theta_lin = a * (d[None, None, :] / d[None, :, None])       # D^-1 A D in normalised coordinates
    theta = torch.cat([theta_lin, torch.zeros(b, 2, 1, device=dev)], dim=2)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # --- photometric
    p2 = (torch.rand(b, 1, 1, 1, generator=gen, device=dev) < cfg.p).float()
    c = 1.0 + (_uniform(gen, (b, 1, 1, 1), cfg.contrast[0], cfg.contrast[1], dev) - 1.0) * p2
    br = _uniform(gen, (b, 1, 1, 1), -cfg.brightness, cfg.brightness, dev) * p2
    out = ((out - 0.5) * c + 0.5 + br).clamp(0.0, 1.0)
    p3 = (torch.rand(b, 1, 1, 1, generator=gen, device=dev) < cfg.p).float()
    g = 1.0 + (_uniform(gen, (b, 1, 1, 1), cfg.gamma[0], cfg.gamma[1], dev) - 1.0) * p3
    out = out.clamp_min(1e-6) ** g

    # --- stroke thickness
    ink = 1.0 - out
    dil = F.max_pool2d(ink, 3, 1, 1)
    ero = -F.max_pool2d(-ink, 3, 1, 1)
    r = torch.rand(b, 1, 1, 1, generator=gen, device=dev)
    ink = torch.where(r < cfg.morph, dil, torch.where(r < 2 * cfg.morph, ero, ink))
    return (1.0 - ink).clamp(0.0, 1.0)
