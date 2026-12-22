#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
In-canvas latent prefix conditioning for HunyuanVideo 1.5 I2V (Media-MCP).

HunyuanVideo15ImageToVideo builds the I2V conditioning by VAE-encoding a start image. For block chaining the
start state is the previous block's tail LATENT, which must not be decoded and re-encoded (the colour map
breaks). This node does the same job directly from a latent:

1. concat_latent_image: zeros with the prefix latent in the first k temporal frames (raw VAE latent space,
   exactly like HunyuanVideo15ImageToVideo stores its encoded start image);
2. concat_mask: 0 for the k prefix frames, 1 for the frames to generate (same convention as the native node);
3. latent: the canvas with the prefix pinned in place and noise_mask = 0 on those frames.
"""

from __future__ import annotations
import torch
import comfy.model_management
import comfy.utils
import node_helpers


class HunyuanLatentPrefixToVideo:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "prefix_latent": ("LATENT",),
            },
            "optional": {
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "execute"
    CATEGORY = "model/conditioning/hunyuan video"

    def execute(self, positive, negative, latent, prefix_latent, strength=1.0):
        samples = latent["samples"].clone()
        device = comfy.model_management.intermediate_device()
        prefix = prefix_latent["samples"].to(device=samples.device, dtype=samples.dtype)

        if prefix.shape[0] != samples.shape[0]:
            prefix = prefix[:1].repeat(samples.shape[0], 1, 1, 1, 1)
        if prefix.shape[-2:] != samples.shape[-2:]:
            prefix = comfy.utils.common_upscale(prefix, samples.shape[-1], samples.shape[-2], "bilinear", "center")

        k = min(prefix.shape[2], samples.shape[2])
        samples[:, :, :k] = prefix[:, :, :k]

        concat_image = torch.zeros_like(samples)
        concat_image[:, :, :k] = prefix[:, :, :k]
        concat_mask = torch.ones((1, 1, samples.shape[2], samples.shape[3], samples.shape[4]),
                                 device=samples.device, dtype=samples.dtype)
        concat_mask[:, :, :k] = 0.0

        values = {"concat_latent_image": concat_image, "concat_mask": concat_mask}
        positive = node_helpers.conditioning_set_values(positive, values)
        negative = node_helpers.conditioning_set_values(negative, values)

        noise_mask = torch.ones((samples.shape[0], 1, samples.shape[2], 1, 1), dtype=torch.float32, device=samples.device)
        noise_mask[:, :, :k] = max(0.0, 1.0 - float(strength))

        out = dict(latent)
        out["samples"] = samples
        out["noise_mask"] = noise_mask
        return (positive, negative, out)
