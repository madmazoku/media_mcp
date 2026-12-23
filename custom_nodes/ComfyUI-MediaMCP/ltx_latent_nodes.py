#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Native In-Canvas Latent Prefix Conditioning for LTX-2.3 (Media-MCP).
Replaces the flawed LTXVAddLatentGuide + LTXVCropGuides pattern (which appended tokens
to the attention sequence while leaving the canvas as pure white noise).

1. In-Canvas Latent Replacement:
   Directly pins prefix latent frames into the target video latent canvas:
   samples[:, :, :k] = prefix_latent[:, :, :k]
2. Diffusion Forcing (Noise Masking):
   Generates a denoise mask:
   noise_mask[:, :, :k] = 0.0 (completely freezes prefix frames from white noise addition)
   noise_mask[:, :, k:] = 1.0 (allows full diffusion for newly generated core frames)
3. Spatial Upscaling & Matching:
   Ensures prefix spatial size matches target latent size (height // 32, width // 32).
"""

from __future__ import annotations
import torch
import comfy.model_management
import comfy.utils

from .prefix_utils import fit_prefix_to_canvas, prefix_noise_mask


class LTXLatentPrefixToVideo:
    """
    LTX-2.3 In-Canvas Latent Prefix Conditioning.
    Pins the prefix latent directly into the target latent tensor and sets noise_mask=0
    for the prefix frames, allowing seamless diffusion of subsequent core frames.
    """
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "latent": ("LATENT",),
                "prefix_latent": ("LATENT",),
            },
            "optional": {
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "execute"
    CATEGORY = "model/conditioning/ltxv"

    def execute(self, latent, prefix_latent, strength=1.0):
        samples = latent["samples"].clone()
        src_samples = prefix_latent["samples"]

        # src_samples shape: [B, 128, T, H, W] for LTX-2.3; matched to the canvas' batch and spatial size
        p_samples, k = fit_prefix_to_canvas(src_samples, samples)

        # In-canvas latent injection: pin the prefix frames directly into the canvas
        samples[:, :, :k] = p_samples[:, :, :k]

        # Diffusion Forcing: 0.0 = completely preserved (no noise added / no denoise), 1.0 = fully diffused.
        # No mask ramp after the prefix: frames k.. hold an EMPTY canvas, so any mask value below 1.0 there
        # drags them toward flat gray instead of smoothing the seam. (ramp_latents is a CFG ramp, Wan/Hunyuan only.)
        out = dict(latent)
        out["samples"] = samples
        out["noise_mask"] = prefix_noise_mask(samples, k, strength)
        return (out,)
