"""Helpers shared by the latent-prefix nodes (LTX, Hunyuan): fit a saved tail latent into a target canvas."""

from __future__ import annotations
from typing import Tuple

import torch
import comfy.utils


def fit_prefix_to_canvas(prefix: torch.Tensor, canvas: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """
    Moves the prefix latent [B, C, T, H, W] onto the canvas' device/dtype, matches its batch size and spatial size,
    and returns it together with k, the number of prefix frames that fit into the canvas.
    """
    p = prefix.to(device=canvas.device, dtype=canvas.dtype)
    if p.shape[0] < canvas.shape[0]:
        p = p[:1].repeat(canvas.shape[0], 1, 1, 1, 1)
    elif p.shape[0] > canvas.shape[0]:
        p = p[:canvas.shape[0]]
    if p.shape[-2:] != canvas.shape[-2:]:
        p = comfy.utils.common_upscale(p, canvas.shape[-1], canvas.shape[-2], "bilinear", "center")
    return p, min(p.shape[2], canvas.shape[2])


def prefix_noise_mask(canvas: torch.Tensor, k: int, strength: float) -> torch.Tensor:
    """Per-frame denoise mask [B, 1, T, 1, 1]: 1.0 = diffuse, (1 - strength) on the first k pinned frames."""
    mask = torch.ones((canvas.shape[0], 1, canvas.shape[2], 1, 1), dtype=torch.float32, device=canvas.device)
    mask[:, :, :k] = max(0.0, 1.0 - float(strength))
    return mask
