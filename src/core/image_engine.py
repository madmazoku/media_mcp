#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Image Engine for media_mcp.
Routes requests through the polymorphic Generator Strategy & Factory pattern.
Supports FLUX.1 Dev, FLUX.2 Klein (ComfyUI) and SDXL / Pony / Illustrious (A1111).
Renders all images at optimal ~1.0 MP native dimensions (64px grid for SDXL, 16px grid for FLUX)
with matching aspect ratio, then resizes via Lanczos to the requested target resolution.
"""

from __future__ import annotations
import sys
import json
import math
import uuid
import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

from . import config
from .generators import (
    create_image_generator,
    get_image_generator_class,
    IMAGE_GENERATOR_REGISTRY,
    ImageRequest,
    snap_to_16,
    set_image_progress_callback,
)


def log(msg: str):
    sys.stderr.write(f"[image-engine] {msg}\n")
    sys.stderr.flush()


def get_temp_dir() -> Path:
    """Returns configured TEMP_DIR if valid, or a standard safe system temporary directory."""
    return config.get_temp_dir()


def set_global_progress_callback(cb):
    set_image_progress_callback(cb)


def _opt(params: Dict[str, Any], key: str, default: Any) -> Any:
    """Returns params[key], treating a missing key AND an explicit JSON null as 'use the default'."""
    val = params.get(key)
    return default if val is None else val


def _images_dir() -> Path:
    """Configured images output directory (falls back to the temp dir when unset/not created yet)."""
    if config.OUTPUT_IMG_DIR and Path(config.OUTPUT_IMG_DIR).is_dir():
        return Path(config.OUTPUT_IMG_DIR)
    return get_temp_dir()


def calculate_native_dimensions(
    image_input: Any,
    target_area: int = 1024 * 1024,
    multiple_of: Optional[int] = None,
    min_dim: int = 512,
    max_dim: int = 1536,
    engine: str = "sdxl"
) -> Tuple[int, int]:
    """
    Calculates optimal ~1.0 MP native (width, height) preserving the input aspect ratio:
    - Uses 64px quantization step for SDXL UNet (8x VAE * 8x UNet downsampling)
    - Uses 16px quantization step for FLUX DiT (8x VAE * 2x2 patch size)
    Clamps dimensions to [min_dim, max_dim] to prevent degenerate diffusion geometries.
    """
    from PIL import Image

    if isinstance(image_input, (tuple, list)) and len(image_input) >= 2:
        src_w, src_h = int(image_input[0]), int(image_input[1])
    elif isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            src_w, src_h = img.size
    else:
        src_w, src_h = image_input.size

    if src_w <= 0 or src_h <= 0:
        return (1024, 1024)

    if multiple_of is None:
        eng_lower = str(engine or "sdxl").strip().lower()
        try:
            from .generators import get_image_generator_class
            multiple_of = get_image_generator_class(eng_lower).spatial_stride
        except Exception:
            multiple_of = 64 if eng_lower == "sdxl" else 16

    ar = src_w / src_h
    ideal_h = math.sqrt(target_area / ar)
    ideal_w = ideal_h * ar

    # Clamp to [min_dim, max_dim] by scaling BOTH sides together so the aspect ratio survives
    # (independent per-axis clamping used to squash e.g. 3:1 into ~2.6:1).
    biggest = max(ideal_w, ideal_h)
    if biggest > max_dim:
        k = max_dim / biggest
        ideal_w, ideal_h = ideal_w * k, ideal_h * k
    smallest = min(ideal_w, ideal_h)
    if smallest < min_dim:
        k = min_dim / smallest
        ideal_w, ideal_h = ideal_w * k, ideal_h * k

    def _on_grid(v: float, lo: bool) -> int:
        q = (math.floor(v / multiple_of) if lo else math.ceil(v / multiple_of)) * multiple_of
        return max(min_dim, min(max_dim, int(q)))

    # Quantize to the stride grid choosing the neighbouring grid point whose aspect ratio is closest to the
    # source (small penalty for drifting away from the target area) instead of rounding each side blindly.
    best: Optional[Tuple[float, int, int]] = None
    for cand_w in {_on_grid(ideal_w, True), _on_grid(ideal_w, False)}:
        for cand_h in {_on_grid(ideal_h, True), _on_grid(ideal_h, False)}:
            err = abs(math.log(cand_w / cand_h) - math.log(ar)) + 0.25 * abs(math.log(cand_w * cand_h / target_area))
            if best is None or err < best[0]:
                best = (err, cand_w, cand_h)
    assert best is not None
    return best[1], best[2]


def _outpaint_blend_px(new_w: int, new_h: int) -> int:
    """Width (px) of the soft transition that reaches from the new border into the original picture.

    A configurable share (`outpaint_blend_percent`) of the shorter original side, capped at a quarter of it so the
    transitions of opposite sides can never swallow the picture; 0 disables the transition.
    """
    share = max(0, int(config.OUTPAINT_BLEND_PERCENT))
    return min(round(min(new_w, new_h) * share / 100), min(new_w, new_h) // 4)


def _make_Mask_for_outpaint(
    width: int,
    height: int,
    new_w: int,
    new_h: int,
    offset_x: int,
    offset_y: int,
    user_mask_l: Any = None
) -> Any:
    """
    Creates an 8-bit grayscale ('L') outpainting mask using pure PIL (no numpy required):
    255 in the padded borders, 0 (or user_mask_l) over the original, a linear ramp 255 -> 0 reaching
    `_outpaint_blend_px` pixels into the original on every side that was extended (sides without padding stay
    untouched), and a radius-4 Gaussian feather on top.
    """
    from PIL import Image, ImageChops, ImageFilter

    base_mask = Image.new("L", (width, height), 255)
    if user_mask_l is not None:
        scaled_user_m = user_mask_l.resize((new_w, new_h), Image.Resampling.BILINEAR)
        base_mask.paste(scaled_user_m, (offset_x, offset_y))
    else:
        center_zero = Image.new("L", (new_w, new_h), 0)
        base_mask.paste(center_zero, (offset_x, offset_y))

    blend = _outpaint_blend_px(new_w, new_h)
    if blend > 0:
        ramp = Image.linear_gradient("L")  # 0 (top) -> 255 (bottom)
        down = ramp.resize((new_w, blend), Image.Resampling.BILINEAR)  # 0 -> 255 downwards
        up = down.transpose(Image.Transpose.FLIP_TOP_BOTTOM)  # 255 -> 0 downwards
        right_ramp = ramp.transpose(Image.Transpose.ROTATE_90)  # 0 on the left -> 255 on the right
        to_right = right_ramp.resize((blend, new_h), Image.Resampling.BILINEAR)
        to_left = to_right.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        layer = Image.new("L", (width, height), 0)
        if offset_y > 0:
            layer.paste(up, (offset_x, offset_y))
        if height - (offset_y + new_h) > 0:
            layer.paste(down, (offset_x, offset_y + new_h - blend))
        side = Image.new("L", (width, height), 0)
        if offset_x > 0:
            side.paste(to_left, (offset_x, offset_y))
        if width - (offset_x + new_w) > 0:
            side.paste(to_right, (offset_x + new_w - blend, offset_y))
        base_mask = ImageChops.lighter(base_mask, ImageChops.lighter(layer, side))

    return base_mask.filter(ImageFilter.GaussianBlur(radius=4))


def _pad_image_mirrored(scaled_im: Any, width: int, height: int, offset_x: int, offset_y: int) -> Any:
    """
    Pads scaled_im into a (width, height) canvas by tiling it in every direction with mirrored neighbours
    (odd columns flipped horizontally, odd rows flipped vertically, corners both), so lines and colours continue
    across the original borders for any padding width, then keeps the window that matches the canvas.
    The new area is only context for the diffusion pass: the mask repaints it.
    """
    from PIL import Image

    new_w, new_h = scaled_im.size
    mirrored = scaled_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    canvas = Image.new("RGB", (width, height))

    cols_before = -(-offset_x // new_w)
    cols_after = -(-(width - offset_x - new_w) // new_w)
    rows_before = -(-offset_y // new_h)
    rows_after = -(-(height - offset_y - new_h) // new_h)
    for row in range(-max(0, rows_before), 1 + max(0, rows_after)):
        for col in range(-max(0, cols_before), 1 + max(0, cols_after)):
            tile = mirrored if col % 2 else scaled_im
            if row % 2:
                tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            canvas.paste(tile, (offset_x + col * new_w, offset_y + row * new_h))
    return canvas


class _ImageRequestError(Exception):
    """A request problem that is reported to the caller as {'error': ...} instead of being raised."""


def _find_on_disk(raw_path: str) -> Optional[Path]:
    """Resolves a user-supplied path: as given, then relative to cwd, the images dir and the workflows dir."""
    p = Path(raw_path)
    if p.is_file():
        return p
    for parent_cand in [Path.cwd(), _images_dir(), Path(config.WORKFLOWS_DIR or ".")]:
        cand = parent_cand / raw_path
        if cand.is_file():
            return cand
    return None


def _resolve_target_size(params: Dict[str, Any], fit_mode: Any) -> Tuple[int, int]:
    """Validates the fit/width/height/image_path combination and returns the requested (width, height) on the 16px grid."""
    if fit_mode:
        if not params.get("image_path"):
            raise _ImageRequestError("Parameter 'fit' requires 'image_path' to be provided.")
        if fit_mode not in ("crop", "outpaint"):
            raise _ImageRequestError(f"Invalid fit mode '{fit_mode}'. Allowed values: 'crop', 'outpaint'.")
        if not (params.get("width") and params.get("height")):
            raise _ImageRequestError("Parameter 'fit' requires both 'width' and 'height' to be explicitly specified.")
        return snap_to_16(int(params["width"])), snap_to_16(int(params["height"]))
    if params.get("image_path") and (params.get("width") or params.get("height")):
        raise _ImageRequestError(
            "Manual 'width' and 'height' cannot be combined with 'image_path' unless 'fit' is specified ('crop' or 'outpaint')."
        )
    return snap_to_16(int(_opt(params, "width", 1024))), snap_to_16(int(_opt(params, "height", 1024)))


def _resolve_run_naming(params: Dict[str, Any]) -> Tuple[str, str]:
    """Returns (run_prefix, output file name): an explicit prefix, else derived from custom_filename, else timestamp+random."""
    run_prefix = str(params.get("run_prefix") or "").strip()
    custom_fn = params.get("custom_filename")
    if not run_prefix:
        if custom_fn:
            stem = Path(custom_fn).stem
            for suffix in ("-final", "-poster", "-anchor"):
                if stem.endswith(suffix):
                    stem = stem[:-len(suffix)]
                    break
            run_prefix = stem
        else:
            run_prefix = f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    return run_prefix, custom_fn or f"{run_prefix}-final.png"


def _load_user_mask(source_path: str, raw_mask: str) -> Tuple[str, Any]:
    """Finds the inpainting mask, checks that its aspect ratio matches the source (<= 1%) and returns (path, L-mode image)."""
    from PIL import Image

    p_mask = _find_on_disk(raw_mask)
    if p_mask is None:
        raise _ImageRequestError(f"Inpainting mask file not found on disk: {raw_mask}")
    mask_path = p_mask.resolve().as_posix()
    try:
        with Image.open(source_path) as s_im, Image.open(mask_path) as m_im:
            s_w, s_h = s_im.size
            m_w, m_h = m_im.size
            ar_src = s_w / max(1, s_h)
            ar_mask = m_w / max(1, m_h)
            diff_pct = abs(ar_mask - ar_src) / ar_src
            if diff_pct > 0.01:
                raise _ImageRequestError(
                    f"Aspect ratio mismatch between source image ({s_w}x{s_h}, AR {ar_src:.2f}) "
                    f"and inpainting mask ({m_w}x{m_h}, AR {ar_mask:.2f}, difference {diff_pct * 100:.1f}% > 1.0%). "
                    f"Mask aspect ratio must match source image aspect ratio."
                )
            if m_im.mode in ("RGBA", "LA"):
                alpha = m_im.split()[-1]
                extrema = alpha.getextrema()
                return mask_path, (alpha if extrema[0] != extrema[1] else m_im.convert("L"))
            return mask_path, m_im.convert("L")
    except _ImageRequestError:
        raise
    except Exception as ex:
        raise _ImageRequestError(f"Failed to validate inpainting mask: {ex}")


def _write_spec(run_prefix: str, spec: Dict[str, Any], fallback_dir: Path) -> str:
    """Writes <run_prefix>-spec.json to the workflows dir (or fallback_dir) and returns its path; a write failure only warns."""
    workflows_dir = Path(config.WORKFLOWS_DIR) if config.WORKFLOWS_DIR and Path(config.WORKFLOWS_DIR).is_dir() else fallback_dir
    spec_path = (workflows_dir / f"{run_prefix}-spec.json").resolve().as_posix()
    try:
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2, ensure_ascii=False)
        log(f"Saved resolved image specification: {spec_path}")
    except Exception as ex:
        log(f"Warning: Failed to save image spec to {spec_path}: {ex}")
    return spec_path


def _prepare_source_image(
    params: Dict[str, Any], fit_mode: Any, engine_name: str, run_prefix: str,
    target_w: int, target_h: int, prompt: str, source_path: str, user_mask_l: Any,
) -> Dict[str, Any]:
    """Normalises the img2img source (and mask) to the engine's native size according to `fit`.

    Returns a dict: source_path, mask_path, native (w, h), target (w, h) and, for a passive crop, `passive_image` (the
    cropped PIL image that has to be saved without any diffusion).
    """
    from PIL import Image

    out: Dict[str, Any] = {"source_path": source_path, "mask_path": None, "passive_image": None}
    temp_dir = get_temp_dir()
    try:
        with Image.open(source_path) as src_im:
            cur_w, cur_h = src_im.size
            if not fit_mode:
                # Without fit, target resolution is the optimal ~1MP native bucket for the source aspect ratio
                native_w, native_h = calculate_native_dimensions((cur_w, cur_h), engine=engine_name)
                target_w, target_h = native_w, native_h
            else:
                native_w, native_h = calculate_native_dimensions((target_w, target_h), engine=engine_name)

            if fit_mode == "crop":
                scale = max(native_w / cur_w, native_h / cur_h)
                new_w = max(1, round(cur_w * scale))
                new_h = max(1, round(cur_h * scale))
                scaled_im = src_im.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
                left = (new_w - native_w) // 2
                top = (new_h - native_h) // 2
                cropped_im = scaled_im.crop((left, top, left + native_w, top + native_h))

                norm_path = temp_dir / f"{run_prefix}-crop.png"
                cropped_im.save(norm_path, format="PNG")
                out["source_path"] = norm_path.resolve().as_posix()
                log(f"Cropped img2img source with fit='crop' from {cur_w}x{cur_h} to native {native_w}x{native_h}: {out['source_path']}")

                if user_mask_l is not None:
                    scaled_mask = user_mask_l.resize((new_w, new_h), Image.Resampling.BILINEAR)
                    cropped_mask = scaled_mask.crop((left, top, left + native_w, top + native_h))
                    norm_mask_path = temp_dir / f"{run_prefix}-crop-mask.png"
                    cropped_mask.save(norm_mask_path, format="PNG")
                    out["mask_path"] = norm_mask_path.resolve().as_posix()
                    log(f"Cropped inpainting mask with fit='crop' to native {native_w}x{native_h}: {out['mask_path']}")

                # Passive crop adaptation: no prompt, no mask and no explicit denoise -> crop to the target
                # resolution without a destructive empty-prompt diffusion pass
                if not prompt and user_mask_l is None and "denoise" not in params:
                    out["passive_image"] = cropped_im.copy()

            elif fit_mode == "outpaint":
                scale = min(native_w / cur_w, native_h / cur_h)
                new_w = max(1, round(cur_w * scale))
                new_h = max(1, round(cur_h * scale))
                scaled_im = src_im.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
                offset_x = (native_w - new_w) // 2
                offset_y = (native_h - new_h) // 2

                padded_im = _pad_image_mirrored(scaled_im, native_w, native_h, offset_x, offset_y)
                norm_path = temp_dir / f"{run_prefix}-outpaint.png"
                padded_im.save(norm_path, format="PNG")
                out["source_path"] = norm_path.resolve().as_posix()
                log(f"Padded img2img source with fit='outpaint' from {cur_w}x{cur_h} to native {native_w}x{native_h}: {out['source_path']}")

                feathered_mask = _make_Mask_for_outpaint(native_w, native_h, new_w, new_h, offset_x, offset_y, user_mask_l)
                norm_mask_path = temp_dir / f"{run_prefix}-outpaint-mask.png"
                feathered_mask.save(norm_mask_path, format="PNG")
                out["mask_path"] = norm_mask_path.resolve().as_posix()
                log(f"Generated feathered outpaint mask at native {native_w}x{native_h}: {out['mask_path']}")

            else:
                log(f"Auto-calculated native resolution for img2img: {native_w}x{native_h} (source: {source_path})")
                if cur_w != native_w or cur_h != native_h:
                    resized_im = src_im.convert("RGB").resize((native_w, native_h), Image.Resampling.LANCZOS)
                    norm_path = temp_dir / f"{run_prefix}-norm.png"
                    resized_im.save(norm_path, format="PNG")
                    out["source_path"] = norm_path.resolve().as_posix()
                    log(f"Resized img2img source image from {cur_w}x{cur_h} to native {native_w}x{native_h}: {out['source_path']}")
                if user_mask_l is not None:
                    resized_mask = user_mask_l.resize((native_w, native_h), Image.Resampling.BILINEAR)
                    norm_mask_path = temp_dir / f"{run_prefix}-norm-mask.png"
                    resized_mask.save(norm_mask_path, format="PNG")
                    out["mask_path"] = norm_mask_path.resolve().as_posix()
                    log(f"Prepared normalized inpainting mask at native {native_w}x{native_h}: {out['mask_path']}")
    except Exception as ex:
        raise _ImageRequestError(f"Failed to pre-process source image/mask: {ex}")

    out["native"] = (native_w, native_h)
    out["target"] = (target_w, target_h)
    return out


def _resolution_warnings(engine_name: str, target_w: int, target_h: int, native_w: int, native_h: int) -> List[str]:
    """Non-fatal warnings about aspect ratio and resolution bounds."""
    warnings: List[str] = []
    req_ar = target_w / max(1, target_h)
    if req_ar > 2.4 or req_ar < (1.0 / 2.4):
        warnings.append(
            f"Requested aspect ratio ({target_w}x{target_h}, AR={req_ar:.2f}) exceeds optimal diffusion "
            f"bounds [1:2.4 .. 2.4:1] for engine '{engine_name}'."
        )
    if target_w * target_h > int(1.1 * 1024 * 1024):
        warnings.append(
            f"Target resolution ({target_w}x{target_h}) exceeds optimal ~1.0 MP native generation "
            f"({native_w}x{native_h}); output was upscaled via Lanczos."
        )
    for w_msg in warnings:
        log(f"Warning: {w_msg}")
    return warnings


def _resolved_spec(params: Dict[str, Any], **overrides: Any) -> Dict[str, Any]:
    spec = {k: v for k, v in params.items() if k not in ("custom_filename", "run_prefix")}
    spec.update(overrides)
    return spec


def generate_image(params: Dict[str, Any]) -> Tuple[bool, Optional[str], Optional[str], Dict[str, Any]]:
    """
    Unified entry point for image generation across all engines (SDXL, Pony, FLUX.1, FLUX.2).
    Takes a canonical image_spec dictionary matching schemas/requests/image_generate.json.
    Returns: (success, image_path, None, metadata)
    """
    try:
        return _generate_image(params)
    except _ImageRequestError as ex:
        return False, None, None, {"error": str(ex)}


def _generate_image(params: Dict[str, Any]) -> Tuple[bool, Optional[str], Optional[str], Dict[str, Any]]:
    from PIL import Image

    prompt = str(params.get("prompt") or "").strip()
    if not prompt and not params.get("image_path"):
        raise _ImageRequestError("Parameter 'prompt' is required for image generation when 'image_path' is not specified")

    raw_engine = str(params.get("engine") or "").strip().lower()
    if not raw_engine:
        raise _ImageRequestError("Parameter 'engine' is required for image generation")
    if raw_engine not in IMAGE_GENERATOR_REGISTRY:
        raise _ImageRequestError(
            f"Unsupported image engine '{raw_engine}'. Allowed values: {list(IMAGE_GENERATOR_REGISTRY.keys())}"
        )
    engine_name = raw_engine
    gen_cls = IMAGE_GENERATOR_REGISTRY[raw_engine]

    model = str(params.get("model") or params.get("checkpoint") or "").strip()
    if not model:
        raise _ImageRequestError("Parameter 'model' is required for image generation")

    steps = int(params["steps"]) if params.get("steps") is not None else None
    seed = int(_opt(params, "seed", -1))
    negative_prompt = params.get("negative_prompt", "")
    sampler = params.get("sampler") or params.get("sampler_name")

    resolved_defaults = gen_cls.resolve_components(model, settings=params) if hasattr(gen_cls, "resolve_components") else {}
    default_cfg = resolved_defaults.get("cfg", gen_cls.default_cfg)
    cfg_val = float(_opt(params, "cfg", default_cfg))
    default_guidance = resolved_defaults.get("guidance", gen_cls.default_guidance if gen_cls.default_guidance is not None else cfg_val)
    guidance_val = float(_opt(params, "guidance", default_guidance))

    loras: Optional[List[Dict[str, Any]]] = None
    if "loras" in params and isinstance(params["loras"], list):
        loras = params["loras"]
    elif "lora" in params and params["lora"]:
        loras = [{"name": str(params["lora"]), "strength": float(_opt(params, "lora_strength", 0.8))}]

    fit_mode = params.get("fit")
    target_w, target_h = _resolve_target_size(params, fit_mode)
    denoise_val = float(_opt(params, "denoise", 0.85 if fit_mode == "outpaint" else 0.65))
    run_prefix, custom_fn = _resolve_run_naming(params)

    source_img_path = None
    original_source_path = None
    prepared_mask_path = None
    original_mask_path = None
    warnings: List[str] = []

    if params.get("image_path"):
        found = _find_on_disk(params["image_path"])
        if found is None:
            raise _ImageRequestError(f"Source image for img2img not found on disk: {params['image_path']}")
        original_source_path = found.resolve().as_posix()

        user_mask_l = None
        if params.get("mask_path"):
            original_mask_path, user_mask_l = _load_user_mask(original_source_path, params["mask_path"])

        prepared = _prepare_source_image(
            params, fit_mode, engine_name, run_prefix, target_w, target_h, prompt, original_source_path, user_mask_l
        )
        source_img_path = prepared["source_path"]
        prepared_mask_path = prepared["mask_path"]
        native_w, native_h = prepared["native"]
        target_w, target_h = prepared["target"]

        if prepared["passive_image"] is not None:
            log(f"Passive crop adaptation: saving cropped image without diffusion to {custom_fn}")
            out_p = Path(custom_fn) if Path(custom_fn).is_absolute() else (_images_dir() / custom_fn)
            try:
                out_p.parent.mkdir(parents=True, exist_ok=True)
                final_im = prepared["passive_image"]
                if (native_w, native_h) != (target_w, target_h):
                    final_im = final_im.resize((target_w, target_h), Image.Resampling.LANCZOS)
                final_im.save(out_p, format="PNG")
            except Exception as ex:
                raise _ImageRequestError(f"Failed to pre-process source image/mask: {ex}")

            spec_path = _write_spec(run_prefix, _resolved_spec(
                params, engine=engine_name, model=model, seed=seed, width=target_w, height=target_h,
                fit=fit_mode, image_path=original_source_path or source_img_path,
            ), out_p.parent)
            return True, out_p.resolve().as_posix(), None, {
                "run_prefix": run_prefix,
                "spec_path": spec_path,
                "seed": seed,
                "width": target_w,
                "height": target_h,
                "native_width": native_w,
                "native_height": native_h,
                "engine": engine_name,
                "model": model,
                "passive_crop": True,
            }
    elif params.get("mask_path"):
        raise _ImageRequestError("Parameter 'mask_path' requires 'image_path' to be provided.")
    else:
        if denoise_val != 1.0:
            log(f"Notice: Normalizing denoise from {denoise_val} to 1.0 for pure txt2img generation.")
            denoise_val = 1.0
        native_w, native_h = calculate_native_dimensions((target_w, target_h), engine=engine_name)

    warnings = _resolution_warnings(engine_name, target_w, target_h, native_w, native_h)

    try:
        generator = create_image_generator(engine_name, settings=params)
    except Exception as ex:
        raise _ImageRequestError(f"Failed to instantiate generator for engine '{engine_name}': {ex}")

    req = ImageRequest(
        prompt=prompt,
        negative_prompt=negative_prompt,
        model=model,
        width=native_w,
        height=native_h,
        steps=steps,
        cfg=cfg_val,
        guidance=guidance_val,
        sampler=sampler,
        seed=seed,
        loras=loras,
        image_path=source_img_path,
        mask_path=prepared_mask_path,
        fit=fit_mode,
        denoise=denoise_val,
        custom_filename=custom_fn,
        run_prefix=run_prefix
    )

    try:
        res = generator.generate(req)
        if not res.success or not res.image_path:
            return False, None, None, {"error": res.error or f"{engine_name.upper()} generation failed"}

        p_img = Path(res.image_path)

        # Post-generation Lanczos resize from optimal native (native_w, native_h) to requested (target_w, target_h)
        if (native_w, native_h) != (target_w, target_h) and p_img.is_file():
            try:
                with Image.open(p_img) as gen_im:
                    if gen_im.size != (target_w, target_h):
                        resized_out = gen_im.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
                        resized_out.save(p_img, format="PNG")
                        log(f"Resized generated image from native {native_w}x{native_h} to target {target_w}x{target_h}: {p_img}")
            except Exception as ex:
                log(f"Warning: Failed to resize generated image to target {target_w}x{target_h}: {ex}")

        actual_seed = res.metadata.get("seed", seed)

        spec = _resolved_spec(params, engine=engine_name, model=res.metadata.get("model") or model, seed=actual_seed)
        if not (params.get("image_path") and not fit_mode):
            spec["width"] = target_w
            spec["height"] = target_h
        if fit_mode:
            spec["fit"] = fit_mode
        if original_source_path or source_img_path:
            spec["image_path"] = original_source_path or source_img_path
            spec["denoise"] = denoise_val
        if original_mask_path:
            spec["mask_path"] = original_mask_path
        elif prepared_mask_path and fit_mode == "outpaint":
            spec["mask_path"] = prepared_mask_path

        res.metadata["run_prefix"] = run_prefix
        res.metadata["spec_path"] = _write_spec(run_prefix, spec, p_img.parent)
        res.metadata["seed"] = actual_seed
        res.metadata["width"] = target_w
        res.metadata["height"] = target_h
        res.metadata["native_width"] = native_w
        res.metadata["native_height"] = native_h
        if warnings:
            res.metadata["warnings"] = warnings

        return True, res.image_path, None, res.metadata
    except Exception as ex:
        # Backend HTTP errors, malformed LoRA entries, disk errors...: always answer with a structured error.
        log(f"Image generation raised {type(ex).__name__}: {ex}")
        return False, None, None, {"error": f"{engine_name} generation failed: {type(ex).__name__}: {ex}"}
    finally:
        from . import comfy_client
        if comfy_client.is_interrupted():
            comfy_client.reset_interrupt()


def generate_anchor_frame(
    anchor_meta: Dict[str, Any],
    width: int = 832,
    height: int = 480
) -> Tuple[bool, str, Optional[str], Dict[str, Any]]:
    """
    Generates or verifies an anchor keyframe for a scene using strict schema fields.
    Supports:
    1. Ready keyframe: {"keyframe_path": "path/to/image.png"} -> returns existing file directly (no generation).
    2. img2img refinement: {"image_path": "path/to/image.png", "prompt": "..."} -> runs img2img through generate_image().
    3. txt2img generation: {"prompt": "..."} (no image_path) -> runs txt2img through generate_image().
    Returns: (success, image_path_or_error, None, metadata)
    """
    keyframe_path = anchor_meta.get("keyframe_path")
    if keyframe_path:
        p = Path(keyframe_path)
        if not p.is_file():
            for base in [Path.cwd(), _images_dir(), Path(config.WORKFLOWS_DIR or ".")]:
                cand = base / keyframe_path
                if cand.is_file():
                    p = cand
                    break
        if p.is_file():
            log(f"Using ready anchor keyframe: {p}")
            return True, p.resolve().as_posix(), None, {}
        return False, f"Anchor keyframe_path not found on disk: {keyframe_path}", None, {}

    has_prompt = bool(anchor_meta.get("prompt", "").strip())
    has_image = bool(str(anchor_meta.get("image_path") or "").strip())
    if not has_prompt and not has_image:
        return False, "Prompt is required for anchor image generation when neither keyframe_path nor image_path is specified", None, {}

    gen_params = dict(anchor_meta)
    if not (gen_params.get("image_path") and not gen_params.get("fit")):
        if "width" not in gen_params:
            gen_params["width"] = width
        if "height" not in gen_params:
            gen_params["height"] = height

    success, out_path, _, meta = generate_image(gen_params)
    if not success or not out_path:
        return False, meta.get("error", "Anchor image generation failed"), None, meta
    return True, out_path, None, meta
