#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model-aware LoRA compatibility from safetensors headers only (no weights are read).

A LoRA patches linear/conv layers with a low-rank pair: `down` [r, in, ...] and `up` [out, r, ...]. The target layer
of the base model has weight [out, in, ...]. Comparing those shapes layer by layer tells whether a LoRA fits a
concrete checkpoint, independent of its name, metadata or architecture family.

Verdicts: True (fits), False (does not fit), None (cannot tell: unknown key layout, LoKr/LoHa, no overlap...).
Callers keep their own family/metadata heuristics for None.
"""

from __future__ import annotations
import re
from typing import Any, Dict, Optional, Set, Tuple

# <module>.<lora suffix>: diffusers/PEFT (lora_A/B), kohya (lora_down/up), ComfyUI-style (lora.down/up)
_PAIR_RGX = re.compile(r"^(?P<base>.+?)\.(?:lora_(?P<ab>[AB])(?:\.[\w-]+)?|lora_(?P<du>down|up)|lora\.(?P<du2>down|up))\.weight$")

_LORA_PREFIXES = ("base_model.model.", "diffusion_model.", "transformer.", "unet.", "model.diffusion_model.", "model.")
_MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.", "transformer.")
_TEXT_ENCODER_MARKERS = ("lora_te", "text_encoder", "te_", "te.")

MIN_MATCHED_LAYERS = 3        # overlapping layers needed to trust a layer-by-layer verdict
MAX_MISMATCH_RATIO = 0.02     # tolerated share of mismatching layers among matched ones
MIN_PAIRS_FOR_DIM_CHECK = 8   # LoRAs smaller than this are not judged by dimension vocabulary
MIN_DIM_OVERLAP = 0.5         # share of LoRA layers whose in/out dims exist in the model


def _shape(info: Any) -> Optional[Tuple[int, ...]]:
    if isinstance(info, dict) and isinstance(info.get("shape"), list):
        try:
            return tuple(int(x) for x in info["shape"])
        except (TypeError, ValueError):
            return None
    return None


def _strip(name: str, prefixes: Tuple[str, ...]) -> str:
    changed = True
    while changed:
        changed = False
        for p in prefixes:
            if name.startswith(p):
                name = name[len(p):]
                changed = True
    return name


def _lora_modules(lora_header: Dict[str, Any]) -> Dict[str, Tuple[int, int]]:
    """{normalised module name: (in_features, out_features)} for diffusion-model layers of a LoRA."""
    down: Dict[str, Tuple[int, ...]] = {}
    up: Dict[str, Tuple[int, ...]] = {}
    for key, info in lora_header.items():
        if key == "__metadata__":
            continue
        m = _PAIR_RGX.match(key)
        if not m:
            continue
        shp = _shape(info)
        if not shp or len(shp) < 2:
            continue
        base = m.group("base")
        if base.startswith(_TEXT_ENCODER_MARKERS):
            continue
        if base.startswith("lora_unet_"):
            norm = base[len("lora_unet_"):]
        else:
            norm = _strip(base, _LORA_PREFIXES).replace(".", "_")
        role = m.group("ab") or m.group("du") or m.group("du2")
        (down if role in ("A", "down") else up)[norm] = shp
    return {n: (down[n][1], up[n][0]) for n in down if n in up}


def _model_layers(model_header: Dict[str, Any]) -> Tuple[Dict[str, Tuple[int, ...]], Set[int]]:
    """({normalised layer name: weight shape}, set of all feature dimensions) for 2-D+ weights of a model."""
    layers: Dict[str, Tuple[int, ...]] = {}
    dims: Set[int] = set()
    for key, info in model_header.items():
        if key == "__metadata__" or not key.endswith(".weight"):
            continue
        shp = _shape(info)
        if not shp or len(shp) < 2:
            continue
        layers[_strip(key[:-len(".weight")], _MODEL_PREFIXES).replace(".", "_")] = shp
        dims.update(shp[:2])
    return layers, dims


def lora_fits_model(lora_header: Optional[Dict[str, Any]], model_header: Optional[Dict[str, Any]]) -> Optional[bool]:
    """True/False when the LoRA's layer shapes (do not) fit the model; None when this cannot be decided."""
    if not isinstance(lora_header, dict) or not isinstance(model_header, dict) or not lora_header or not model_header:
        return None
    modules = _lora_modules(lora_header)
    if not modules:
        return None
    layers, dims = _model_layers(model_header)
    if not layers:
        return None

    matched = mismatched = 0
    for name, (in_f, out_f) in modules.items():
        w = layers.get(name)
        if w is None:
            continue
        matched += 1
        if w[0] != out_f or w[1] != in_f:
            mismatched += 1
    if matched >= MIN_MATCHED_LAYERS:
        return mismatched / matched <= MAX_MISMATCH_RATIO

    # Layer names do not line up (different naming scheme or a different architecture): judge by dimensions only,
    # and only to reject - a matching vocabulary does not prove compatibility.
    if len(modules) >= MIN_PAIRS_FOR_DIM_CHECK:
        inside = sum(1 for in_f, out_f in modules.values() if in_f in dims and out_f in dims)
        if inside / len(modules) < MIN_DIM_OVERLAP:
            return False
    return None


# --- SDXL sub-families -----------------------------------------------------------------------------------------
# Pony and Illustrious/NoobAI checkpoints share the SDXL layers, so shapes cannot tell their LoRAs apart. Training
# metadata and tags can; file names and folders are the last resort. Anything not clearly one of them stays "unknown" and is never filtered out.

_PONY_RGX = re.compile(r"pony(?!tail)|pdxl|\(pony\)")
_ILLUSTRIOUS_RGX = re.compile(r"illustrious|ilxl|noobai|noob[-_ ]?xl|\(illustrious\)|(?:^|[_\-. /])ill(?:$|[_\-. /])")
_ILLUSTRIOUS_TAG_RGX = re.compile(r'"(?:newest|very awa|absurdres)"')


def _one_family(found: Set[str]) -> Optional[str]:
    return next(iter(found)) if len(found) == 1 else None


def _classify(text: str) -> Set[str]:
    found: Set[str] = set()
    if _PONY_RGX.search(text):
        found.add("pony")
    if _ILLUSTRIOUS_RGX.search(text):
        found.add("illustrious")
    return found


def lora_sdxl_subfamily(header: Optional[Dict[str, Any]], filename: str = "") -> Optional[str]:
    """'pony' / 'illustrious' when the LoRA says so unambiguously.

    Content first (tag set it was trained on, name of the model it was trained on); the file name / folder is only
    consulted when the content says nothing. Contradicting signals within one tier give None.
    """
    meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
    meta = meta if isinstance(meta, dict) else {}

    content = _classify(str(meta.get("ss_sd_model_name") or meta.get("sshs_model_name") or "").lower())
    tags = str(meta.get("ss_tag_frequency") or "")
    if "score_9" in tags:
        content.add("pony")
    if _ILLUSTRIOUS_TAG_RGX.search(tags):
        content.add("illustrious")
    if content:
        return _one_family(content)
    return _one_family(_classify(str(filename or "").replace("\\", "/").lower()))


def model_sdxl_subfamily(model_name: str, header: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """'pony' / 'illustrious' for a checkpoint: its own metadata first, then (last resort) file name and folder."""
    meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
    meta = meta if isinstance(meta, dict) else {}
    own = " ".join(
        str(meta.get(k) or "") for k in ("modelspec.title", "modelspec.architecture", "modelspec.description",
                                         "ss_sd_model_name", "ss_base_model_version")
    ).lower()
    content = _classify(own)
    if content:
        return _one_family(content)
    return _one_family(_classify(str(model_name or "").replace("\\", "/").lower()))


def sdxl_subfamilies_conflict(lora_sub: Optional[str], model_sub: Optional[str]) -> bool:
    """True only when both are known and different."""
    return bool(lora_sub and model_sub and lora_sub != model_sub)
