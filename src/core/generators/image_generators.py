#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image Generators for media_mcp.
Polymorphic strategy implementations for SDXL / Pony (A1111), FLUX.1 Dev (ComfyUI), and FLUX.2 Klein (ComfyUI).
"""

from __future__ import annotations
import re
import json
import sys
import time
import uuid
import random
import base64
import datetime
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import config
from .. import comfy_client
from .. import a1111_client
from .. import discovery
from .. import lora_inspector
from .base import normalize_lora_name, get_lora_strength, BaseGenerator, ImageRequest, GenerationResult, snap_to_16, snap_to_step

# ---------------------------------------------------------------------------
# Token-bounded name heuristics (plain substring tests misfire: 'xl' in 'xlabs', 'wan' in 'swan', '_f1' in '_f16')
# ---------------------------------------------------------------------------
_XL_RGX = re.compile(r"xl(?![a-z])")
_OTHER_ARCH_NAME_RGX = re.compile(r"flux1|flux[-_ ]?2|klein|hunyuan|krea[-_]?2|(?<![a-z])(?:wan|ltx)(?![a-z])")
_FLUX2_NAME_RGX = re.compile(r"flux[-_ ]?2|klein")
_KREA2_NAME_RGX = re.compile(r"krea[-_]?2")
_PROFILE_TOKEN_RGX = re.compile(r"(?<![a-z0-9])(raw|base)(?![a-z0-9])")


def _has_f_tag(fn_lower: str, n: int) -> bool:
    """True for a '_f1' / '_f2' family tag, but not for '_f16', '_f2v', ..."""
    return re.search(rf"_f{n}(?![a-z0-9])", fn_lower) is not None


_DOUBLE_IDX_RGX = re.compile(r"double_blocks[._](\d+)")
_SINGLE_IDX_RGX = re.compile(r"single_blocks[._](\d+)")
_KREA2_LORA_KEY_RGX = re.compile(
    r"txtfusion|text_fusion"                                            # text-fusion tower (all Krea 2 formats)
    r"|(?<![a-z])blocks[._]\d+[._]attn[._](?:gate|wq|wk|wv|wo|to_gate)"   # kohya / ComfyUI / diffusers naming
)


def _flux_lora_signature(header: Dict[str, Any]) -> Optional[str]:
    """
    Tells FLUX.1 from FLUX.2 LoRAs by structure (ground truth from real checkpoints):
      FLUX.1     hidden 3072, double blocks 0..18, single 0..37
      Klein-4B   hidden 3072, double 0..4,  single 0..19   (shared 'stream_modulation' tensors)
      Klein-9B   hidden 4096, double 0..7,  single 0..23
      FLUX.2 dev hidden 6144, double 0..7,  single 0..47
    Returns 'flux1', 'flux2' or None when the header carries no usable evidence.
    """
    keys = [k for k in header.keys() if k != "__metadata__"]
    if not any("double_blocks" in k or "single_blocks" in k for k in keys):
        return None
    if any("stream_modulation" in k for k in keys):
        return "flux2"

    hidden = None
    for k in keys:
        low = k.lower()
        if "double_blocks" in low and ("lora_down" in low or "lora_a" in low) and ("qkv" in low or "img_mlp" in low):
            info = header.get(k)
            if isinstance(info, dict) and isinstance(info.get("shape"), list) and len(info["shape"]) >= 2:
                hidden = int(info["shape"][1])
                break
    if hidden in (4096, 6144):
        return "flux2"

    d_idx = [int(m.group(1)) for k in keys for m in [_DOUBLE_IDX_RGX.search(k)] if m]
    s_idx = [int(m.group(1)) for k in keys for m in [_SINGLE_IDX_RGX.search(k)] if m]
    if d_idx and max(d_idx) >= 8:
        return "flux1"
    if hidden == 3072:
        # same hidden size for FLUX.1 and Klein-4B: only the (smaller) Klein-4B block range tells them apart
        if d_idx and max(d_idx) <= 4 and (not s_idx or max(s_idx) <= 19):
            return "flux2"
        return "flux1"
    return None


def _lora_structure_family(header: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    Structure-first LoRA verdict from tensor names/shapes alone: 'sdxl', 'flux1', 'flux2', 'krea2',
    or None when the header carries no decisive evidence (callers may then fall back to metadata and names).
    """
    if not (isinstance(header, dict) and header):
        return None
    keys = [k for k in header.keys() if k != "__metadata__"]
    if not keys:
        return None
    if Krea2ImageGenerator._header_looks_like_krea2_lora(header):
        return "krea2"
    sig = _flux_lora_signature(header)
    if sig in ("flux1", "flux2"):
        return sig
    sample = " ".join(keys[:120]).lower()
    if "lora_te1_" in sample or "lora_te2_" in sample or "conditioner_embedders" in sample:
        return "sdxl"
    return None


def log(msg: str):
    sys.stderr.write(f"[image-generators] {msg}\n")
    sys.stderr.flush()


_IMAGE_PROGRESS_CALLBACK = None


def set_image_progress_callback(cb):
    global _IMAGE_PROGRESS_CALLBACK
    _IMAGE_PROGRESS_CALLBACK = cb


class BaseImageGenerator(BaseGenerator):
    """Abstract base class for image generators."""

    kind = "image"
    default_cfg: float = 7.0
    default_guidance: Optional[float] = None
    default_steps: int = 30
    default_sampler: str = "euler"
    default_scheduler: Optional[str] = None
    allow_unclassified_loras: bool = False

    @classmethod
    def get_samplers(cls, model: str = "") -> List[str]:
        return [cls.default_sampler]

    def metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "settings": dict(self.settings)
        }


class SdxlImageGenerator(BaseImageGenerator):
    """
    SDXL / Pony / Illustrious generator communicating with Automatic1111 REST API.
    Handles negative prompts, CFG scaling, Euler a sampler, and dynamic LoRA tags.
    """

    service = "automatic1111"
    engine_id = "sdxl"
    family = "sdxl"
    spatial_stride: int = 64
    default_cfg: float = 7.0
    default_guidance: Optional[float] = None
    default_steps: int = 30
    default_sampler: str = "Euler"
    default_scheduler: Optional[str] = None
    allow_unclassified_loras: bool = True

    @classmethod
    def get_samplers(cls, model: str = "") -> List[str]:
        try:
            raw_samplers = a1111_client.get_samplers()
            sampler_names = [s.get("name") for s in raw_samplers if s.get("name")]
        except Exception as ex:
            log(f"Notice: Failed to fetch A1111 samplers dynamically: {ex}")
            sampler_names = [
                "Euler a", "Euler", "DPM++ 2M Karras", "DPM++ SDE Karras",
                "DPM++ 2S a Karras", "Restart", "UniPC", "DDIM"
            ]

        mod = str(model).lower()
        is_pony = "pony" in mod or "score_" in mod
        preferred = "Euler a" if is_pony else "Euler"

        sorted_samplers = []
        if preferred in sampler_names:
            sorted_samplers.append(preferred)
        for s in sampler_names:
            if s not in sorted_samplers:
                sorted_samplers.append(s)
        return sorted_samplers

    @classmethod
    def resolve_components(
        cls,
        model_name: str,
        header: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        mod_lower = str(model_name).lower()
        is_pony = "pony" in mod_lower or "score_" in mod_lower
        comps = {
            "cfg": 5.5 if is_pony else 7.0,
            "steps": 30,
            "sampler": "Euler a" if is_pony else "Euler",
        }
        if settings:
            for k in ("cfg", "steps", "sampler"):
                if k in settings and settings[k] is not None:
                    comps[k] = settings[k]
        return comps

    @classmethod
    def matches_model(cls, header: Dict[str, Any], filename: str = "") -> bool:
        fn_lower = Path(filename).name.lower() if filename else ""
        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()

        if any(x in fn_lower for x in ("sdxl", "pony", "illustrious", "animagine")):
            return True
        if any(x in arch_meta for x in ("sdxl", "pony")):
            return True

        tensor_keys = [k for k in header.keys() if k != "__metadata__"] if isinstance(header, dict) else []
        if tensor_keys:
            if any("conditioner.embedders.1" in k or "label_emb.0.0.weight" in k for k in tensor_keys):
                return True
        return False

    @classmethod
    def matches_lora(
        cls,
        header: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
        filename: str = ""
    ) -> bool:
        meta = meta or {}
        # Structure first: tensor evidence beats metadata and file names
        family = _lora_structure_family(header)
        if family is not None:
            return family == "sdxl"
        fn_lower = Path(filename).name.lower() if filename else ""
        base_ver = str(meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or "").lower()

        if any(x in base_ver for x in ("sdxl", "pony", "illustrious", "animagine")) or (_XL_RGX.search(fn_lower) is not None or any(x in fn_lower for x in ("sdxl", "pony", "illustrious", "animagine"))):
            return True

        if header and isinstance(header, dict):
            tensor_keys = [k for k in header.keys() if k != "__metadata__"]
            sample = " ".join(tensor_keys[:120]).lower()
            if "lora_te1_" in sample or "lora_te2_" in sample or "conditioner_embedders" in sample:
                return True
        return False

    def generate(self, request: ImageRequest) -> GenerationResult:
        model = str(request.model or self.settings.get("model") or self.settings.get("checkpoint") or "").strip()
        if not model:
            return GenerationResult(success=False, error="Parameter 'model' is required for SDXL image generation.")

        current_model = a1111_client.get_current_model() or ""
        if not current_model or model.lower() not in current_model.lower():
            log(f"Switching A1111 model to: {model}")
            if not a1111_client.set_model(model):
                return GenerationResult(
                    success=False,
                    error=f"Failed to switch Automatic1111 checkpoint to '{model}'."
                )
            current_model = model

        model_lower = (model + " " + current_model).lower()
        is_pony = any(x in model_lower for x in ("pony", "score_")) or "score_" in request.prompt.lower()

        cfg = float(request.cfg if request.cfg is not None else self.settings.get("cfg", 7.0))
        if is_pony and abs(cfg - 7.0) < 0.01:
            cfg = 5.5

        sampler = request.sampler or self.settings.get("sampler") or self.settings.get("sampler_name")
        if not sampler and is_pony:
            sampler = "Euler a"

        gen_w = snap_to_16(request.width or self.settings.get("width", 1024))
        gen_h = snap_to_16(request.height or self.settings.get("height", 1024))

        steps = int(request.steps or self.settings.get("steps", 30))
        seed = random.randint(1, 10**14) if request.seed in (-1, None) else int(request.seed)
        negative_prompt = request.negative_prompt or self.settings.get("negative_prompt", "ugly, deformed, low quality, bad anatomy")

        # Process prompt and append multiple LoRAs if requested
        prompt_text = request.prompt.strip()
        if request.loras:
            lora_tags = []
            for item in request.loras:
                l_name = str(item.get("name") or "").strip()
                l_strength = get_lora_strength(item, 0.8)
                if l_name and l_name.lower() not in ("none", "disabled", "false", ""):
                    base_name = l_name[:-12] if l_name.endswith(".safetensors") else l_name
                    lora_tags.append(f"<lora:{base_name}:{l_strength}>")
            if lora_tags:
                prompt_text = f"{prompt_text} {' '.join(lora_tags)}"

        payload: Dict[str, Any] = {
            "prompt": prompt_text,
            "negative_prompt": negative_prompt,
            "steps": steps,
            "cfg_scale": cfg,
            "width": gen_w,
            "height": gen_h,
            "seed": seed
        }
        if sampler:
            payload["sampler_name"] = sampler

        if request.is_img2img:
            if not Path(request.image_path).is_file():
                return GenerationResult(success=False, error=f"Source image not found on disk: {request.image_path}")
            with open(request.image_path, "rb") as f:
                init_b64 = base64.b64encode(f.read()).decode("utf-8")
            payload["init_images"] = [init_b64]
            payload["denoising_strength"] = float(request.denoise)
            if request.is_inpaint and request.mask_path:
                if not Path(request.mask_path).is_file():
                    return GenerationResult(success=False, error=f"Mask image not found on disk: {request.mask_path}")
                with open(request.mask_path, "rb") as f:
                    mask_b64 = base64.b64encode(f.read()).decode("utf-8")
                payload["mask"] = mask_b64
                payload["mask_blur"] = 0
                payload["inpainting_fill"] = 1  # preserve original image under mask
                payload["inpaint_full_res"] = False
                payload["mask_round"] = False  # Prevent A1111 from binarizing continuous mask (np.around)
                if "override_settings" not in payload:
                    payload["override_settings"] = {}
                payload["override_settings"]["overlay_inpaint"] = False

        cb = request.progress_callback or _IMAGE_PROGRESS_CALLBACK
        stop_event = threading.Event()

        def poll_heartbeat():
            start_t = time.time()
            while not stop_event.wait(3.0):
                try:
                    p_data = a1111_client.get_progress()
                    prog = float(p_data.get("progress", 0.0))
                    eta = float(p_data.get("eta_relative", 0.0))
                    state = p_data.get("state", {})
                    step = state.get("sampling_step", 0)
                    total_steps = state.get("sampling_steps", 0)
                    elapsed = int(time.time() - start_t)

                    if total_steps > 0:
                        msg = f"A1111 rendering: step {step}/{total_steps} ({int(prog * 100)}%, ETA: {eta:.1f}s, elapsed: {elapsed}s)"
                    else:
                        msg = f"A1111 rendering in progress (elapsed: {elapsed}s)..."

                    if cb:
                        try:
                            cb(msg, prog, 1.0)
                        except Exception:
                            pass
                    log(msg)
                except Exception:
                    pass

        t = threading.Thread(target=poll_heartbeat, daemon=True)
        t.start()
        try:
            if request.is_img2img:
                res = a1111_client.img2img(payload)
            else:
                res = a1111_client.txt2img(payload)
            images = res.get("images", [])
            if not images:
                return GenerationResult(success=False, error="A1111 returned no images")

            raw_b64 = images[0].split(",", 1)[-1]
            raw_bytes = base64.b64decode(raw_b64)

            info_raw = res.get("info")
            if isinstance(info_raw, str) and info_raw.strip():
                try:
                    info_obj = json.loads(info_raw)
                    if isinstance(info_obj, dict) and info_obj.get("seed") is not None:
                        seed = int(info_obj["seed"])
                except Exception:
                    pass

            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            req_hash = uuid.uuid4().hex[:6]
            run_prefix = request.run_prefix or f"{timestamp}-{req_hash}"
            save_filename = request.custom_filename or f"{run_prefix}-final.png"
            p_save = Path(save_filename)
            out_dir = Path(config.OUTPUT_IMG_DIR) if config.OUTPUT_IMG_DIR else Path(config.get_temp_dir())
            final_path = (p_save if p_save.is_absolute() else (out_dir / p_save)).resolve().as_posix()

            Path(final_path).parent.mkdir(parents=True, exist_ok=True)
            with open(final_path, "wb") as f:
                f.write(raw_bytes)

            meta = {
                "engine": "sdxl",
                "mode": "inpaint" if request.is_inpaint else ("img2img" if request.is_img2img else "txt2img"),
                "model": current_model,
                "width": gen_w,
                "height": gen_h,
                "steps": steps,
                "cfg": cfg,
                "sampler": sampler,
                "seed": seed,
                "loras": request.loras or []
            }
            if request.is_img2img:
                meta["source_image_path"] = request.image_path
                meta["denoise"] = float(request.denoise)
            if request.is_inpaint:
                meta["mask_path"] = request.mask_path
            if request.fit:
                meta["fit"] = request.fit

            return GenerationResult(success=True, image_path=final_path, file_path=final_path, metadata=meta)
        except Exception as ex:
            return GenerationResult(success=False, error=str(ex))
        finally:
            stop_event.set()
            t.join(timeout=1.0)


class Flux1ImageGenerator(BaseImageGenerator):
    """
    FLUX.1 Dev generator via ComfyUI.
    Uses DualCLIPLoader (T5XXL + CLIP-L), FluxGuidance, and standard Euler/beta sampling.
    Dynamically chains LoraLoaderModelOnly nodes for multiple LoRAs.
    """

    service = "comfyui"
    engine_id = "flux1"
    family = "flux1"
    spatial_stride: int = 16
    default_cfg: float = 1.0
    default_guidance: Optional[float] = 3.5
    default_steps: int = 28
    default_sampler: str = "euler"
    default_scheduler: Optional[str] = "normal"
    allow_unclassified_loras: bool = True

    @classmethod
    def get_samplers(cls, model: str = "") -> List[str]:
        return ["euler"]

    @classmethod
    def resolve_components(
        cls,
        model_name: str,
        header: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        comps = {
            "text_encoder": "t5xxl_fp16.safetensors",
            "text_encoder_2": "clip_l.safetensors",
            "vae": "ae.safetensors",
            "clip_type": "flux",
            "steps": 28,
            "guidance": 3.5,
        }
        if settings:
            for k in ("text_encoder", "text_encoder_2", "vae", "clip_type", "steps", "guidance"):
                if k in settings and settings[k] is not None:
                    comps[k] = settings[k]
        return comps

    @classmethod
    def matches_model(cls, header: Dict[str, Any], filename: str = "") -> bool:
        fn_lower = Path(filename).name.lower() if filename else ""
        if any(x in fn_lower for x in ("hunyuan", "krea2", "krea-2", "krea_2")) or _FLUX2_NAME_RGX.search(fn_lower) or _has_f_tag(fn_lower, 2):
            return False

        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
        if any(x in arch_meta for x in ("flux2", "klein", "hunyuan", "krea2", "krea-2", "krea_2")):
            return False

        tensor_keys = [k for k in header.keys() if k != "__metadata__"] if isinstance(header, dict) else []
        if not tensor_keys:
            return "flux" in fn_lower or _has_f_tag(fn_lower, 1)

        has_flux_blocks = any("double_blocks." in k or "single_blocks." in k for k in tensor_keys)
        if not has_flux_blocks:
            return False

        if any("hunyuan" in k or "txtfusion." in k for k in tensor_keys):
            return False

        has_block_18 = any("double_blocks.18." in k for k in tensor_keys)
        if has_block_18:
            return True

        for k in ("txt_in.weight", "model.diffusion_model.txt_in.weight"):
            t_info = header.get(k)
            if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list) and len(t_info["shape"]) >= 2:
                if int(t_info["shape"][1]) == 4096:
                    return True

        for k in ("img_in.weight", "model.diffusion_model.img_in.weight"):
            t_info = header.get(k)
            if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list) and len(t_info["shape"]) >= 2:
                if int(t_info["shape"][1]) == 64:
                    return True

        if _has_f_tag(fn_lower, 1) or "flux1" in fn_lower:
            return True

        return not Flux2ImageGenerator.matches_model(header, filename)

    @classmethod
    def matches_lora(
        cls,
        header: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
        filename: str = ""
    ) -> bool:
        meta = meta or {}
        # Structure first: tensor evidence beats metadata and file names
        family = _lora_structure_family(header)
        if family is not None:
            return family == "flux1"
        fn_lower = Path(filename).name.lower() if filename else ""
        if any(x in fn_lower for x in ("hunyuan", "krea2", "krea-2", "krea_2")) or _FLUX2_NAME_RGX.search(fn_lower) or _has_f_tag(fn_lower, 2):
            return False

        base_ver = str(meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or "").lower()
        if any(x in base_ver for x in ("flux2", "klein", "hunyuan", "krea2", "krea-2", "krea_2")):
            return False

        # Structure first: a FLUX.2 / Krea 2 LoRA must never be offered for FLUX.1 (RULES section 2), whatever its name says
        if header and isinstance(header, dict):
            if Krea2ImageGenerator._header_looks_like_krea2_lora(header):
                return False
            sig = _flux_lora_signature(header)
            if sig == "flux2":
                return False
            if sig == "flux1":
                return True

        if "flux1" in base_ver or "flux" in base_ver or "flux1" in fn_lower or "flux" in fn_lower or _has_f_tag(fn_lower, 1):
            return True

        if header and isinstance(header, dict):
            tensor_keys = [k for k in header.keys() if k != "__metadata__"]
            if any("double_blocks" in k or "single_blocks" in k for k in tensor_keys):
                return True
        return False

    def generate(self, request: ImageRequest) -> GenerationResult:
        unet_name = str(request.model or self.settings.get("model") or self.settings.get("checkpoint") or "").strip()
        if not unet_name:
            return GenerationResult(success=False, error="Parameter 'model' is required for FLUX.1 image generation.")

        full_path = discovery._locate_comfy_file(unet_name, ("unet", "diffusion_models", "checkpoints"))
        header = lora_inspector.read_safetensors_header(full_path) if full_path else None

        comps = self.resolve_components(model_name=unet_name, header=header, settings=self.settings)
        clip_name1 = comps.get("text_encoder", "t5xxl_fp16.safetensors")
        clip_name2 = comps.get("text_encoder_2", "clip_l.safetensors")
        vae_name = comps.get("vae", "ae.safetensors")
        clip_type = comps.get("clip_type", "flux")
        default_steps = comps.get("steps", 28)
        default_guidance = comps.get("guidance", 3.5)

        width = snap_to_16(request.width or self.settings.get("width", 1024))
        height = snap_to_16(request.height or self.settings.get("height", 1024))
        seed = random.randint(1, 10**14) if request.seed in (-1, None) else int(request.seed)
        steps = int(request.steps or self.settings.get("steps") or default_steps)
        guidance = float(request.guidance if request.guidance is not None else (self.settings.get("guidance") or default_guidance))

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        req_hash = uuid.uuid4().hex[:6]
        run_prefix = request.run_prefix or f"{timestamp}-{req_hash}"
        full_prompt = request.prompt.strip()

        wf: Dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
            "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": clip_name1, "clip_name2": clip_name2, "type": "flux"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
            "4": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["5", 0], "guidance": guidance}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": full_prompt}},
            "6": {"class_type": "EmptySD3LatentImage", "inputs": {"batch_size": 1, "height": height, "width": width}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": f"{run_prefix}-flux1", "images": ["8", 0]}}
        }

        # Dynamic LoRA chaining
        sampler_model = ["1", 0]
        if request.loras:
            lora_node_id = 20
            for lora_entry in request.loras:
                l_name = str(lora_entry.get("name") or "").strip()
                l_strength = get_lora_strength(lora_entry, 0.8)
                if l_name and l_name.lower() not in ("none", "disabled", "false", ""):
                    lora_fn = normalize_lora_name(l_name)
                    node_key = str(lora_node_id)
                    wf[node_key] = {
                        "class_type": "LoraLoaderModelOnly",
                        "inputs": {"lora_name": lora_fn, "model": sampler_model, "strength_model": l_strength}
                    }
                    sampler_model = [node_key, 0]
                    lora_node_id += 1

        if request.is_img2img:
            if not Path(request.image_path).is_file():
                return GenerationResult(success=False, error=f"Source image not found on disk: {request.image_path}")
            try:
                comfy_input_fn = comfy_client.upload_file_to_comfy(
                    request.image_path,
                    run_prefix=run_prefix,
                    suffix="input"
                )
            except Exception as ex:
                return GenerationResult(success=False, error=f"Failed to prepare input image for ComfyUI: {ex}")
            wf["6"] = {"class_type": "LoadImage", "inputs": {"image": comfy_input_fn}}
            wf["10"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["3", 0]}}
            latent_source = ["10", 0]
            denoise_val = float(request.denoise)
            if request.is_inpaint and request.mask_path:
                if not Path(request.mask_path).is_file():
                    return GenerationResult(success=False, error=f"Mask image not found on disk: {request.mask_path}")
                try:
                    comfy_mask_fn = comfy_client.upload_file_to_comfy(
                        request.mask_path,
                        run_prefix=run_prefix,
                        suffix="mask"
                    )
                except Exception as ex:
                    return GenerationResult(success=False, error=f"Failed to prepare input mask for ComfyUI: {ex}")
                wf["12"] = {"class_type": "LoadImageMask", "inputs": {"image": comfy_mask_fn, "channel": "red"}}
                wf["13"] = {
                    "class_type": "SetLatentNoiseMask",
                    "inputs": {"samples": ["10", 0], "mask": ["12", 0]}
                }
                latent_source = ["13", 0]
        else:
            latent_source = ["6", 0]
            denoise_val = 1.0

        wf["7"] = {
            "class_type": "KSampler",
            "inputs": {
                "cfg": 1.0, "denoise": denoise_val, "latent_image": latent_source,
                "model": sampler_model, "negative": ["5", 0], "positive": ["4", 0],
                "sampler_name": request.sampler or "euler", "scheduler": "beta", "seed": seed, "steps": steps
            }
        }

        log(f"Queuing FLUX.1 Dev image generation: '{full_prompt[:60]}...' ({width}x{height})")
        ok, prompt_id = comfy_client.queue_prompt(wf)
        if not ok:
            return GenerationResult(success=False, error=prompt_id)

        cb = request.progress_callback or _IMAGE_PROGRESS_CALLBACK
        ok, history = comfy_client.wait_for_prompt(prompt_id, timeout=300, progress_callback=cb)
        if not ok:
            return GenerationResult(success=False, error=str(history))

        outputs = history.get("outputs", {})
        images_meta = []
        for node_out in outputs.values():
            if "images" in node_out:
                images_meta.extend(node_out["images"])

        if not images_meta:
            return GenerationResult(success=False, error="No output images produced by ComfyUI")

        first_img = images_meta[0]
        raw_bytes = comfy_client.download_output_file(
            filename=first_img.get("filename"),
            subfolder=first_img.get("subfolder", ""),
            file_type=first_img.get("type", "output")
        )

        save_filename = request.custom_filename or f"{run_prefix}-final.png"
        p_save = Path(save_filename)
        out_dir = Path(config.OUTPUT_IMG_DIR) if config.OUTPUT_IMG_DIR else Path(config.get_temp_dir())
        final_path = (p_save if p_save.is_absolute() else (out_dir / p_save)).resolve().as_posix()

        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        with open(final_path, "wb") as f:
            f.write(raw_bytes)

        meta = {
            "engine": "flux1",
            "mode": "inpaint" if request.is_inpaint else ("img2img" if request.is_img2img else "txt2img"),
            "model": unet_name,
            "width": width,
            "height": height,
            "seed": seed,
            "steps": steps,
            "guidance": guidance,
            "sampler": request.sampler or "euler",
            "loras": request.loras or []
        }
        if request.is_img2img:
            meta["source_image_path"] = request.image_path
            meta["denoise"] = float(request.denoise)
        if request.is_inpaint:
            meta["mask_path"] = request.mask_path
        if request.fit:
            meta["fit"] = request.fit

        return GenerationResult(success=True, image_path=final_path, file_path=final_path, metadata=meta)


class Flux2ImageGenerator(BaseImageGenerator):
    """
    FLUX.2 (Dev & Klein) generator via ComfyUI.
    Uses CLIPLoader with dynamically matched text encoder:
      - FLUX.2 Dev: mistral_3_small_flux2_bf16.safetensors (txt_in dim 15360)
      - FLUX.2 Klein 9B: qwen_3_8b_fp8mixed.safetensors (txt_in dim 12288)
      - FLUX.2 Klein 4B: qwen_3_4b.safetensors (txt_in dim 7680)
    Uses Flux2Scheduler and SamplerCustomAdvanced.
    """

    service = "comfyui"
    engine_id = "flux2"
    family = "flux2"
    spatial_stride: int = 16
    default_cfg: float = 1.0
    default_guidance: Optional[float] = 3.5
    default_steps: int = 4
    default_sampler: str = "euler"
    default_scheduler: Optional[str] = "normal"

    @classmethod
    def get_samplers(cls, model: str = "") -> List[str]:
        return ["euler"]

    PROFILES: Dict[str, Dict[str, Any]] = {
        "dev": {
            "name": "dev",
            "txt_in_dim": 15360,
            "img_in_dim": 128,
            "text_encoder": "mistral_3_small_flux2_bf16.safetensors",
            "vae": "flux2-vae.safetensors",
            "clip_type": "flux2",
            "steps": 28,
            "guidance": 3.5,
        },
        "klein_9b": {
            "name": "klein_9b",
            "txt_in_dim": 12288,
            "img_in_dim": 128,
            "text_encoder": "qwen_3_8b_fp8mixed.safetensors",
            "vae": "flux2-vae.safetensors",
            "clip_type": "flux2",
            "steps": 4,
            "guidance": 3.5,
        },
        "klein_4b": {
            "name": "klein_4b",
            "txt_in_dim": 7680,
            "img_in_dim": 128,
            "text_encoder": "qwen_3_4b.safetensors",
            "vae": "flux2-vae.safetensors",
            "clip_type": "flux2",
            "steps": 4,
            "guidance": 3.5,
        },
        # Non-distilled Klein "base" checkpoints (official Comfy-Org templates): real CFG through CFGGuider
        # (cfg 5, empty negative CLIPTextEncode) and 20 Flux2Scheduler steps instead of FluxGuidance + BasicGuider.
        "klein_9b_base": {
            "name": "klein_9b_base",
            "txt_in_dim": 12288,
            "img_in_dim": 128,
            "text_encoder": "qwen_3_8b_fp8mixed.safetensors",
            "vae": "flux2-vae.safetensors",
            "clip_type": "flux2",
            "steps": 20,
            "guidance": 5.0,
            "cfg_guider": True,
        },
        "klein_4b_base": {
            "name": "klein_4b_base",
            "txt_in_dim": 7680,
            "img_in_dim": 128,
            "text_encoder": "qwen_3_4b.safetensors",
            "vae": "flux2-vae.safetensors",
            "clip_type": "flux2",
            "steps": 20,
            "guidance": 5.0,
            "cfg_guider": True,
        },
    }

    @classmethod
    def resolve_profile_key(cls, model_name: str = "", header: Optional[Dict[str, Any]] = None) -> str:
        """Size profile from the tensor header (or name), switched to the '*_base' variant by a 'base' name token."""
        key = cls._size_profile_key(model_name, header)
        fn_lower = Path(model_name).name.lower() if model_name else ""
        tokens = {m.group(1) for m in _PROFILE_TOKEN_RGX.finditer(fn_lower)}
        if key.startswith("klein_") and "base" in tokens:
            return f"{key}_base"
        return key

    @classmethod
    def _size_profile_key(cls, model_name: str = "", header: Optional[Dict[str, Any]] = None) -> str:
        fn_lower = Path(model_name).name.lower() if model_name else ""
        if header and isinstance(header, dict):
            for k in ("txt_in.weight", "model.diffusion_model.txt_in.weight"):
                t_info = header.get(k)
                if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list) and len(t_info["shape"]) >= 2:
                    dim = int(t_info["shape"][1])
                    if dim == 15360:
                        return "dev"
                    elif dim == 12288:
                        return "klein_9b"
                    elif dim == 7680:
                        return "klein_4b"

            for k in ("double_blocks.0.img_attn.qkv.weight", "model.diffusion_model.double_blocks.0.img_attn.qkv.weight"):
                t_info = header.get(k)
                if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list) and len(t_info["shape"]) >= 2:
                    dim = int(t_info["shape"][1])
                    if dim == 6144:
                        return "dev"
                    elif dim == 4096:
                        return "klein_9b"
                    elif dim == 3072 and ("4b" in fn_lower or not any("double_blocks.18" in x for x in header)):
                        return "klein_4b"

        if "dev" in fn_lower:
            return "dev"
        if "4b" in fn_lower:
            return "klein_4b"
        if "9b" in fn_lower:
            return "klein_9b"
        return "klein_9b"

    @classmethod
    def resolve_components(
        cls,
        model_name: str,
        header: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        key = cls.resolve_profile_key(model_name=model_name, header=header)
        comps = dict(cls.PROFILES.get(key, cls.PROFILES["klein_9b"]))
        if settings:
            for k in ("text_encoder", "vae", "clip_type", "steps", "guidance"):
                if k in settings and settings[k] is not None:
                    comps[k] = settings[k]
        return comps

    @classmethod
    def matches_model(cls, header: Dict[str, Any], filename: str = "") -> bool:
        fn_lower = Path(filename).name.lower() if filename else ""
        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()

        if "flux2" in fn_lower or "klein" in fn_lower or "flux2" in arch_meta or "klein" in arch_meta:
            return True

        tensor_keys = [k for k in header.keys() if k != "__metadata__"] if isinstance(header, dict) else []
        if not tensor_keys:
            return _FLUX2_NAME_RGX.search(fn_lower) is not None or _has_f_tag(fn_lower, 2)

        has_flux_blocks = any("double_blocks." in k or "single_blocks." in k for k in tensor_keys)
        if not has_flux_blocks:
            return False

        has_block_18 = any("double_blocks.18." in k for k in tensor_keys)
        if has_block_18:
            return False

        for k in ("txt_in.weight", "model.diffusion_model.txt_in.weight"):
            t_info = header.get(k)
            if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list) and len(t_info["shape"]) >= 2:
                txt_dim = int(t_info["shape"][1])
                if txt_dim in (15360, 12288, 7680):
                    return True
                if txt_dim == 4096:
                    return False

        for k in ("img_in.weight", "model.diffusion_model.img_in.weight"):
            t_info = header.get(k)
            if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list) and len(t_info["shape"]) >= 2:
                patch_dim = int(t_info["shape"][1])
                if patch_dim == 128:
                    return True
                if patch_dim == 64:
                    return False

        if _has_f_tag(fn_lower, 2):
            return True

        return False

    @classmethod
    def matches_lora(
        cls,
        header: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
        filename: str = ""
    ) -> bool:
        meta = meta or {}
        fn_lower = Path(filename).name.lower() if filename else ""
        base_ver = str(meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or "").lower()

        if "flux2" in base_ver or "klein" in base_ver:
            return True

        if header and isinstance(header, dict):
            if Krea2ImageGenerator._header_looks_like_krea2_lora(header):
                return False
            sig = _flux_lora_signature(header)
            if sig == "flux2":
                return True
            if sig == "flux1":
                return False

        return _FLUX2_NAME_RGX.search(fn_lower) is not None or _has_f_tag(fn_lower, 2)

    def generate(self, request: ImageRequest) -> GenerationResult:
        unet_name = str(request.model or self.settings.get("model") or self.settings.get("checkpoint") or "").strip()
        if not unet_name:
            return GenerationResult(success=False, error="Parameter 'model' is required for FLUX.2 image generation.")

        full_path = discovery._locate_comfy_file(unet_name, ("unet", "diffusion_models", "checkpoints"))
        header = lora_inspector.read_safetensors_header(full_path) if full_path else None

        comps = self.resolve_components(model_name=unet_name, header=header, settings=self.settings)
        clip_name = comps.get("text_encoder", "qwen_3_8b_fp8mixed.safetensors")
        vae_name = comps.get("vae", "flux2-vae.safetensors")
        clip_type = comps.get("clip_type", "flux2")
        default_steps = comps.get("steps", 4)
        default_guidance = comps.get("guidance", 3.5)
        use_cfg_guider = bool(comps.get("cfg_guider"))

        width = snap_to_16(request.width or self.settings.get("width", 1024))
        height = snap_to_16(request.height or self.settings.get("height", 1024))
        seed = random.randint(1, 10**14) if request.seed in (-1, None) else int(request.seed)
        steps = int(request.steps or self.settings.get("steps") or default_steps)
        guidance = float(request.guidance if request.guidance is not None else (self.settings.get("guidance") or default_guidance))

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        req_hash = uuid.uuid4().hex[:6]
        run_prefix = request.run_prefix or f"{timestamp}-{req_hash}"
        full_prompt = request.prompt.strip()

        wf: Dict[str, Any] = {
            "1001": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
            "1002": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "flux2"}},
            "1004": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1002", 0], "text": full_prompt}},
            # FLUX.2 latents are 128-channel at 1/16 resolution: use the native node (as the official templates do), not the SD3 one
            "1007": {"class_type": "EmptyFlux2LatentImage", "inputs": {"batch_size": 1, "height": height, "width": width}},
            "1022": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
            "1023": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": request.sampler or "euler"}},
            "1024": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": width, "height": height}},
            "1010": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
            "1009": {"class_type": "VAEDecode", "inputs": {"samples": ["1021", 0], "vae": ["1010", 0]}},
            "1011": {"class_type": "SaveImage", "inputs": {"filename_prefix": f"{run_prefix}-flux2", "images": ["1009", 0]}}
        }

        guider_model = ["1001", 0]
        if request.loras:
            lora_node_id = 1030
            for lora_entry in request.loras:
                l_name = str(lora_entry.get("name") or "").strip()
                l_strength = get_lora_strength(lora_entry, 0.8)
                if l_name and l_name.lower() not in ("none", "disabled", "false", ""):
                    lora_fn = normalize_lora_name(l_name)
                    node_key = str(lora_node_id)
                    wf[node_key] = {
                        "class_type": "LoraLoaderModelOnly",
                        "inputs": {"lora_name": lora_fn, "model": guider_model, "strength_model": l_strength}
                    }
                    guider_model = [node_key, 0]
                    lora_node_id += 1

        if use_cfg_guider:
            wf["1005"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1002", 0], "text": ""}}
            wf["1006"] = {
                "class_type": "CFGGuider",
                "inputs": {"model": guider_model, "positive": ["1004", 0], "negative": ["1005", 0], "cfg": guidance}
            }
        else:
            wf["1025"] = {"class_type": "FluxGuidance", "inputs": {"conditioning": ["1004", 0], "guidance": guidance}}
            wf["1006"] = {"class_type": "BasicGuider", "inputs": {"model": guider_model, "conditioning": ["1025", 0]}}


        if request.is_img2img:
            if not Path(request.image_path).is_file():
                return GenerationResult(success=False, error=f"Source image not found on disk: {request.image_path}")
            try:
                comfy_input_fn = comfy_client.upload_file_to_comfy(
                    request.image_path,
                    run_prefix=run_prefix,
                    suffix="input"
                )
            except Exception as ex:
                return GenerationResult(success=False, error=f"Failed to prepare input image for ComfyUI: {ex}")
            wf["1007"] = {"class_type": "LoadImage", "inputs": {"image": comfy_input_fn}}
            wf["1008"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["1007", 0], "vae": ["1010", 0]}}
            latent_source = ["1008", 0]
            wf["1026"] = {
                "class_type": "SplitSigmasDenoise",
                "inputs": {
                    "sigmas": ["1024", 0],
                    "denoise": float(request.denoise)
                }
            }
            sigmas_source = ["1026", 1]
            if request.is_inpaint and request.mask_path:
                if not Path(request.mask_path).is_file():
                    return GenerationResult(success=False, error=f"Mask image not found on disk: {request.mask_path}")
                try:
                    comfy_mask_fn = comfy_client.upload_file_to_comfy(
                        request.mask_path,
                        run_prefix=run_prefix,
                        suffix="mask"
                    )
                except Exception as ex:
                    return GenerationResult(success=False, error=f"Failed to prepare input mask for ComfyUI: {ex}")
                wf["1012"] = {"class_type": "LoadImageMask", "inputs": {"image": comfy_mask_fn, "channel": "red"}}
                wf["1013"] = {
                    "class_type": "SetLatentNoiseMask",
                    "inputs": {"samples": ["1008", 0], "mask": ["1012", 0]}
                }
                latent_source = ["1013", 0]
        else:
            latent_source = ["1007", 0]
            sigmas_source = ["1024", 0]

        wf["1021"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["1022", 0], "guider": ["1006", 0], "sampler": ["1023", 0],
                "sigmas": sigmas_source, "latent_image": latent_source
            }
        }

        log(f"Queuing FLUX.2 Klein image generation: '{full_prompt[:60]}...' ({width}x{height})")
        ok, prompt_id = comfy_client.queue_prompt(wf)
        if not ok:
            return GenerationResult(success=False, error=prompt_id)

        cb = request.progress_callback or _IMAGE_PROGRESS_CALLBACK
        ok, history = comfy_client.wait_for_prompt(prompt_id, timeout=300, progress_callback=cb)
        if not ok:
            return GenerationResult(success=False, error=str(history))

        outputs = history.get("outputs", {})
        images_meta = []
        for node_out in outputs.values():
            if "images" in node_out:
                images_meta.extend(node_out["images"])

        if not images_meta:
            return GenerationResult(success=False, error="No output images produced by ComfyUI")

        first_img = images_meta[0]
        raw_bytes = comfy_client.download_output_file(
            filename=first_img.get("filename"),
            subfolder=first_img.get("subfolder", ""),
            file_type=first_img.get("type", "output")
        )

        save_filename = request.custom_filename or f"{run_prefix}-final.png"
        p_save = Path(save_filename)
        out_dir = Path(config.OUTPUT_IMG_DIR) if config.OUTPUT_IMG_DIR else Path(config.get_temp_dir())
        final_path = (p_save if p_save.is_absolute() else (out_dir / p_save)).resolve().as_posix()

        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        with open(final_path, "wb") as f:
            f.write(raw_bytes)

        meta = {
            "engine": "flux2",
            "mode": "inpaint" if request.is_inpaint else ("img2img" if request.is_img2img else "txt2img"),
            "model": unet_name,
            "width": width,
            "height": height,
            "seed": seed,
            "steps": steps,
            "guidance": guidance,
            "sampler": request.sampler or "euler"
        }
        if request.is_img2img:
            meta["source_image_path"] = request.image_path
            meta["denoise"] = float(request.denoise)
        if request.is_inpaint:
            meta["mask_path"] = request.mask_path
        if request.fit:
            meta["fit"] = request.fit

        return GenerationResult(success=True, image_path=final_path, file_path=final_path, metadata=meta)
class SdxlComfyImageGenerator(BaseImageGenerator):
    """
    SDXL / Pony / Illustrious generator communicating with ComfyUI API.
    Supports CheckpointLoaderSimple, Dual CLIP text encoders, dynamic LoRA chaining
    from ComfyUI's models/loras, negative prompts, CFG scaling, img2img, and inpainting.
    """

    service = "comfyui"
    engine_id = "sdxl-comfy"
    family = "sdxl"
    spatial_stride: int = 64
    default_cfg: float = 7.0
    default_guidance: Optional[float] = None
    default_steps: int = 30
    default_sampler: str = "euler"
    default_scheduler: Optional[str] = "normal"

    @classmethod
    def get_samplers(cls, model: str = "") -> List[str]:
        mod = str(model).lower()
        is_pony = "pony" in mod or "score_" in mod
        preferred = "euler_ancestral" if is_pony else "euler"
        all_s = ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde", "ddim", "uni_pc"]
        return [preferred] + [s for s in all_s if s != preferred]

    @classmethod
    def resolve_components(
        cls,
        model_name: str,
        header: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        mod_lower = str(model_name).lower()
        is_pony = "pony" in mod_lower or "score_" in mod_lower
        comps = {
            "cfg": 5.5 if is_pony else 7.0,
            "steps": 30,
            "sampler": "euler_ancestral" if is_pony else "euler",
            "scheduler": "karras" if is_pony else "normal",
        }
        if settings:
            for k in ("cfg", "steps", "sampler", "scheduler"):
                if k in settings and settings[k] is not None:
                    comps[k] = settings[k]
        return comps

    @classmethod
    def matches_model(cls, header: Dict[str, Any], filename: str = "") -> bool:
        fn_lower = Path(filename).name.lower() if filename else ""
        if _OTHER_ARCH_NAME_RGX.search(fn_lower):
            return False

        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
        if any(x in arch_meta for x in ("flux1", "flux2", "wan", "hunyuan", "ltx", "krea2", "krea-2", "krea_2")):
            return False

        if any(x in fn_lower for x in ("sdxl", "pony", "illustrious", "animagine", "netayume")):
            return True
        if any(x in arch_meta for x in ("sdxl", "pony", "illustrious")):
            return True

        tensor_keys = [k for k in header.keys() if k != "__metadata__"] if isinstance(header, dict) else []
        if tensor_keys:
            if any("conditioner.embedders.1" in k or "label_emb.0.0.weight" in k for k in tensor_keys):
                return True
        return False

    @classmethod
    def matches_lora(
        cls,
        header: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
        filename: str = ""
    ) -> bool:
        meta = meta or {}
        # Structure first: tensor evidence beats metadata and file names
        family = _lora_structure_family(header)
        if family is not None:
            return family == "sdxl"
        fn_lower = Path(filename).name.lower() if filename else ""
        if _OTHER_ARCH_NAME_RGX.search(fn_lower):
            return False

        base_ver = str(meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or "").lower()
        if any(x in base_ver for x in ("flux1", "flux2", "wan", "hunyuan", "ltx", "krea2", "krea-2", "krea_2")):
            return False

        if any(x in base_ver for x in ("sdxl", "pony", "illustrious", "animagine")) or (_XL_RGX.search(fn_lower) is not None or any(x in fn_lower for x in ("sdxl", "pony", "illustrious", "animagine"))):
            return True

        if header and isinstance(header, dict):
            tensor_keys = [k for k in header.keys() if k != "__metadata__"]
            sample = " ".join(tensor_keys[:120]).lower()
            if "lora_te1_" in sample or "lora_te2_" in sample or "conditioner_embedders" in sample:
                return True
        return False

    def generate(self, request: ImageRequest) -> GenerationResult:
        ckpt_name = str(request.model or self.settings.get("model") or self.settings.get("checkpoint") or "").strip()
        if not ckpt_name:
            return GenerationResult(success=False, error="Parameter 'model' is required for SDXL ComfyUI image generation.")

        full_path = discovery._locate_comfy_file(ckpt_name, ("checkpoints", "diffusion_models"))
        header = lora_inspector.read_safetensors_header(full_path) if full_path else None
        comps = self.resolve_components(model_name=ckpt_name, header=header, settings=self.settings)

        width = snap_to_step(request.width or self.settings.get("width", 1024), step=self.spatial_stride, default=1024)
        height = snap_to_step(request.height or self.settings.get("height", 1024), step=self.spatial_stride, default=1024)
        seed = random.randint(1, 10**14) if request.seed in (-1, None) else int(request.seed)
        steps = int(request.steps or self.settings.get("steps") or comps.get("steps", 30))
        cfg = float(request.cfg if request.cfg is not None else (self.settings.get("cfg") or comps.get("cfg", 7.0)))
        sampler_name = str(request.sampler or self.settings.get("sampler") or comps.get("sampler", "euler")).strip().lower()
        scheduler = str(self.settings.get("scheduler") or comps.get("scheduler", "normal")).strip().lower()

        # Map common sampler variants to canonical ComfyUI names
        sampler_map = {
            "euler a": "euler_ancestral",
            "euler_a": "euler_ancestral",
            "dpm++ 2m": "dpmpp_2m",
            "dpm++ 2m karras": "dpmpp_2m",
            "dpm++ 2s a": "dpmpp_2s_ancestral",
            "dpm++ sde": "dpmpp_sde",
            "dpm++ sde karras": "dpmpp_sde",
            "ddim": "ddim",
            "uni_pc": "uni_pc",
        }
        if sampler_name in sampler_map:
            sampler_name = sampler_map[sampler_name]

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        req_hash = uuid.uuid4().hex[:6]
        run_prefix = request.run_prefix or f"{timestamp}-{req_hash}"
        full_prompt = request.prompt.strip()
        neg_prompt = (request.negative_prompt or self.settings.get("negative_prompt") or "").strip()

        # Build ComfyUI workflow graph
        wf: Dict[str, Any] = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": full_prompt}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg_prompt}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": f"{run_prefix}-sdxl-comfy", "images": ["8", 0]}}
        }

        cur_model = ["1", 0]
        cur_clip = ["1", 1]

        # Dynamic LoRA chaining (strictly in ComfyUI models/loras)
        if request.loras:
            lora_node_id = 20
            for lora_entry in request.loras:
                l_name = str(lora_entry.get("name") or "").strip()
                l_strength = get_lora_strength(lora_entry, 0.8)
                if l_name and l_name.lower() not in ("none", "disabled", "false", ""):
                    lora_fn = normalize_lora_name(l_name)
                    node_key = str(lora_node_id)
                    wf[node_key] = {
                        "class_type": "LoraLoader",
                        "inputs": {
                            "lora_name": lora_fn,
                            "model": cur_model,
                            "clip": cur_clip,
                            "strength_model": l_strength,
                            "strength_clip": l_strength
                        }
                    }
                    cur_model = [node_key, 0]
                    cur_clip = [node_key, 1]
                    lora_node_id += 1

            # Connect text encoders to the final LoRA-patched CLIP
            wf["2"]["inputs"]["clip"] = cur_clip
            wf["3"]["inputs"]["clip"] = cur_clip

        denoise = 1.0
        latent_input = ["6", 0]

        if request.is_img2img:
            if not Path(request.image_path).is_file():
                return GenerationResult(success=False, error=f"Source image not found: {request.image_path}")
            try:
                uploaded_name = comfy_client.upload_file_to_comfy(
                    request.image_path,
                    run_prefix=run_prefix,
                    suffix="input"
                )
            except Exception as ex:
                return GenerationResult(success=False, error=f"Failed to upload image {request.image_path} to ComfyUI: {ex}")
            wf["10"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_name}}
            wf["11"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["1", 2]}}
            latent_input = ["11", 0]
            denoise = float(request.denoise if request.denoise is not None else 0.65)

            if request.is_inpaint:
                if not Path(request.mask_path).is_file():
                    return GenerationResult(success=False, error=f"Mask image not found: {request.mask_path}")
                try:
                    uploaded_mask = comfy_client.upload_file_to_comfy(
                        request.mask_path,
                        run_prefix=run_prefix,
                        suffix="mask"
                    )
                except Exception as ex:
                    return GenerationResult(success=False, error=f"Failed to upload mask {request.mask_path} to ComfyUI: {ex}")
                wf["12"] = {"class_type": "LoadImageMask", "inputs": {"image": uploaded_mask, "channel": "red"}}
                wf["14"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["11", 0], "mask": ["12", 0]}}
                latent_input = ["14", 0]
        else:
            wf["6"] = {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1, "height": height, "width": width}}
            latent_input = ["6", 0]

        wf["7"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": cur_model,
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": latent_input,
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": denoise
            }
        }

        log(f"Submitting SDXL ComfyUI workflow (prefix={run_prefix}, model={ckpt_name}, {width}x{height}, steps={steps}, cfg={cfg})...")
        ok, prompt_id = comfy_client.queue_prompt(wf)
        if not ok:
            return GenerationResult(success=False, error=f"Failed to queue prompt: {prompt_id}")

        cb = request.progress_callback or _IMAGE_PROGRESS_CALLBACK
        ok, history = comfy_client.wait_for_prompt(prompt_id, timeout=600, progress_callback=cb)
        if not ok:
            return GenerationResult(success=False, error=f"Execution error or timeout: {history}")

        outputs = history.get("outputs", {})
        save_img_out = outputs.get("9", {})
        images = save_img_out.get("images", [])
        if not images:
            return GenerationResult(success=False, error="ComfyUI completed but no output image returned")

        first_img = images[0]
        raw_bytes = comfy_client.download_output_file(
            filename=first_img["filename"],
            subfolder=first_img.get("subfolder", ""),
            file_type=first_img.get("type", "output")
        )

        save_filename = request.custom_filename or f"{run_prefix}-final.png"
        p_save = Path(save_filename)
        out_dir = Path(config.OUTPUT_IMG_DIR) if config.OUTPUT_IMG_DIR else Path(config.get_temp_dir())
        final_path = (p_save if p_save.is_absolute() else (out_dir / p_save)).resolve().as_posix()

        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        with open(final_path, "wb") as f:
            f.write(raw_bytes)

        meta = {
            "engine": "sdxl-comfy",
            "service": "comfyui",
            "mode": "inpaint" if request.is_inpaint else ("img2img" if request.is_img2img else "txt2img"),
            "model": ckpt_name,
            "width": width,
            "height": height,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler": sampler_name,
            "scheduler": scheduler
        }
        if request.is_img2img:
            meta["source_image_path"] = request.image_path
            meta["denoise"] = float(request.denoise)
        if request.is_inpaint:
            meta["mask_path"] = request.mask_path
        if request.fit:
            meta["fit"] = request.fit

        return GenerationResult(success=True, image_path=final_path, file_path=final_path, metadata=meta)



class Krea2ImageGenerator(BaseImageGenerator):
    """
    Krea 2 (Turbo & Raw) generator via ComfyUI.
    Uses UNETLoader, CLIPLoader (type='krea2' for 12-layer Qwen3-VL-4B tap),
    VAELoader (qwen_image_vae.safetensors), ModelSamplingFlux, dynamic LoraLoaderModelOnly
    chaining, and KSampler. Supports txt2img, img2img, and inpainting/outpainting.
    """

    service = "comfyui"
    engine_id = "krea2"
    family = "krea2"
    spatial_stride: int = 16
    default_cfg: float = 1.0
    default_guidance: Optional[float] = None
    default_steps: int = 8
    default_sampler: str = "euler"
    default_scheduler: Optional[str] = "simple"
    allow_unclassified_loras: bool = False

    PROFILES: Dict[str, Dict[str, Any]] = {
        "turbo": {
            "name": "turbo",
            "text_encoder": "qwen3vl_4b_fp8_scaled.safetensors",
            "vae": "qwen_image_vae.safetensors",
            "clip_type": "krea2",
            "steps": 8,
            "cfg": 1.0,
            "sampler": "euler",
            "scheduler": "simple",
            "base_shift": 0.5,
            "max_shift": 1.15,
        },
        "raw": {
            "name": "raw",
            "text_encoder": "qwen3vl_4b_fp8_scaled.safetensors",
            "vae": "qwen_image_vae.safetensors",
            "clip_type": "krea2",
            "steps": 50,
            "cfg": 3.5,
            "sampler": "euler",
            "scheduler": "simple",
            "base_shift": 0.5,
            "max_shift": 1.15,
        },
    }

    @classmethod
    def get_samplers(cls, model: str = "") -> List[str]:
        return ["euler", "dpmpp_2m", "uni_pc"]

    @classmethod
    def resolve_profile_key(cls, model_name: str = "", header: Optional[Dict[str, Any]] = None) -> str:
        fn_lower = Path(model_name).name.lower() if model_name else ""
        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
        if _PROFILE_TOKEN_RGX.search(fn_lower) or _PROFILE_TOKEN_RGX.search(arch_meta):
            return "raw"
        return "turbo"

    @classmethod
    def resolve_components(
        cls,
        model_name: str,
        header: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        key = cls.resolve_profile_key(model_name=model_name, header=header)
        comps = dict(cls.PROFILES.get(key, cls.PROFILES["turbo"]))
        if settings:
            for k in ("text_encoder", "vae", "clip_type", "steps", "cfg", "sampler", "scheduler", "base_shift", "max_shift"):
                if k in settings and settings[k] is not None:
                    comps[k] = settings[k]
        return comps

    @classmethod
    def matches_model(cls, header: Dict[str, Any], filename: str = "") -> bool:
        fn_lower = Path(filename).name.lower() if filename else ""
        if "flux1" in fn_lower or "flux2" in fn_lower or "klein" in fn_lower:
            return False

        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
        if any(x in arch_meta for x in ("krea2", "krea-2", "krea_2")):
            return True

        tensor_keys = [k for k in header.keys() if k != "__metadata__"] if isinstance(header, dict) else []
        if tensor_keys:
            if any("txtfusion." in k for k in tensor_keys):
                return True
            return False

        if any(x in fn_lower for x in ("krea2", "krea-2", "krea_2")):
            return True
        return False

    @classmethod
    def matches_lora(
        cls,
        header: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
        filename: str = ""
    ) -> bool:
        meta = meta or {}
        fn_lower = Path(filename).name.lower() if filename else ""
        base_ver = str(meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or "").lower()

        # Positive evidence first (metadata, then tensor structure, then file name); there is no blacklist step:
        # 'krea2-fluxstyle' or 'krea2_wang' used to be rejected before the Krea check ran.
        if _KREA2_NAME_RGX.search(base_ver):
            return True
        if header and isinstance(header, dict) and cls._header_looks_like_krea2_lora(header):
            return True
        return _KREA2_NAME_RGX.search(fn_lower) is not None

    @staticmethod
    def _header_looks_like_krea2_lora(header: Dict[str, Any]) -> bool:
        """
        Krea 2 LoRA key families seen in the wild (all verified on real files):
          kohya      lora_unet_blocks_N_attn_{gate,wq,wk,wv,wo}, lora_unet_txtfusion_*
          ComfyUI    diffusion_model.blocks.N.attn.gate.*, diffusion_model.txtfusion.*  (also LoKr)
          diffusers  transformer.text_fusion.*, transformer.img_in / final_layer
        """
        tensor_keys = [k for k in header.keys() if k != "__metadata__"]
        if not tensor_keys:
            return False
        if any("double_blocks" in k or "single_blocks" in k for k in tensor_keys):
            return False  # FLUX family naming
        if any(_KREA2_LORA_KEY_RGX.search(k) for k in tensor_keys):
            return True
        # Last resort: 28-block stack (index 27) with the 6144-wide patch embedding
        if any("blocks.27." in k or "blocks_27_" in k for k in tensor_keys):
            for k in ("transformer.img_in.lora_B.weight", "img_in.lora_B.weight", "first.lora_B.weight",
                      "diffusion_model.first.lora_B.weight", "lora_unet_first.lora_up.weight"):
                t_info = header.get(k)
                if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list) and len(t_info["shape"]) >= 2:
                    if int(t_info["shape"][0]) == 6144:
                        return True
        return False

    def generate(self, request: ImageRequest) -> GenerationResult:
        unet_name = str(request.model or self.settings.get("model") or self.settings.get("checkpoint") or "").strip()
        if not unet_name:
            return GenerationResult(success=False, error="Parameter 'model' is required for Krea 2 image generation.")

        full_path = discovery._locate_comfy_file(unet_name, ("unet", "diffusion_models", "checkpoints"))
        header = lora_inspector.read_safetensors_header(full_path) if full_path else None
        comps = self.resolve_components(model_name=unet_name, header=header, settings=self.settings)

        clip_name = comps.get("text_encoder", "qwen3vl_4b_fp8_scaled.safetensors")
        vae_name = comps.get("vae", "qwen_image_vae.safetensors")
        clip_type = comps.get("clip_type", "krea2")
        base_shift = float(comps.get("base_shift", 0.5))
        max_shift = float(comps.get("max_shift", 1.15))

        width = snap_to_step(request.width or self.settings.get("width", 1024), step=self.spatial_stride, default=1024)
        height = snap_to_step(request.height or self.settings.get("height", 1024), step=self.spatial_stride, default=1024)
        seed = random.randint(1, 10**14) if request.seed in (-1, None) else int(request.seed)
        steps = int(request.steps or self.settings.get("steps") or comps.get("steps", 8))

        if request.cfg is not None:
            cfg = float(request.cfg)
        elif self.settings.get("cfg") is not None:
            cfg = float(self.settings["cfg"])
        else:
            cfg = float(comps.get("cfg", 1.0))

        sampler_name = str(request.sampler or self.settings.get("sampler") or comps.get("sampler", "euler")).strip().lower()
        scheduler = str(self.settings.get("scheduler") or comps.get("scheduler", "simple")).strip().lower()

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        req_hash = uuid.uuid4().hex[:6]
        run_prefix = request.run_prefix or f"{timestamp}-{req_hash}"
        full_prompt = request.prompt.strip()
        neg_prompt = (request.negative_prompt or self.settings.get("negative_prompt") or "").strip()

        wf: Dict[str, Any] = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": clip_type}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": full_prompt}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": f"{run_prefix}-krea2", "images": ["8", 0]}}
        }

        # Negative conditioning: ConditioningZeroOut for CFG<=1.0 without negative_prompt, else CLIPTextEncode
        if cfg <= 1.0 and not neg_prompt:
            wf["5"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}
        else:
            wf["5"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": neg_prompt}}

        # Dynamic LoRA chaining via LoraLoaderModelOnly
        cur_model = ["1", 0]
        if request.loras:
            lora_node_id = 20
            for lora_entry in request.loras:
                l_name = str(lora_entry.get("name") or "").strip()
                l_strength = get_lora_strength(lora_entry, 0.8)
                if l_name and l_name.lower() not in ("none", "disabled", "false", ""):
                    lora_fn = normalize_lora_name(l_name)
                    node_key = str(lora_node_id)
                    wf[node_key] = {
                        "class_type": "LoraLoaderModelOnly",
                        "inputs": {
                            "lora_name": lora_fn,
                            "model": cur_model,
                            "strength_model": l_strength
                        }
                    }
                    cur_model = [node_key, 0]
                    lora_node_id += 1

        # Resolution-aware flow-matching shift
        wf["6"] = {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": cur_model,
                "max_shift": max_shift,
                "base_shift": base_shift,
                "width": width,
                "height": height
            }
        }

        denoise = 1.0
        if request.is_img2img:
            if not Path(request.image_path).is_file():
                return GenerationResult(success=False, error=f"Source image not found: {request.image_path}")
            try:
                uploaded_name = comfy_client.upload_file_to_comfy(
                    request.image_path,
                    run_prefix=run_prefix,
                    suffix="input"
                )
            except Exception as ex:
                return GenerationResult(success=False, error=f"Failed to upload image {request.image_path} to ComfyUI: {ex}")
            wf["10"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_name}}
            wf["11"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["3", 0]}}
            latent_input = ["11", 0]
            denoise = float(request.denoise if request.denoise is not None else 0.65)

            if request.is_inpaint:
                if not Path(request.mask_path).is_file():
                    return GenerationResult(success=False, error=f"Mask image not found: {request.mask_path}")
                try:
                    uploaded_mask = comfy_client.upload_file_to_comfy(
                        request.mask_path,
                        run_prefix=run_prefix,
                        suffix="mask"
                    )
                except Exception as ex:
                    return GenerationResult(success=False, error=f"Failed to upload mask {request.mask_path} to ComfyUI: {ex}")
                wf["12"] = {"class_type": "LoadImageMask", "inputs": {"image": uploaded_mask, "channel": "red"}}
                wf["14"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["11", 0], "mask": ["12", 0]}}
                latent_input = ["14", 0]
        else:
            wf["10"] = {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1, "height": height, "width": width}}
            latent_input = ["10", 0]

        wf["7"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["6", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": latent_input,
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": denoise
            }
        }

        log(f"Submitting Krea 2 workflow (prefix={run_prefix}, profile={comps.get('name', 'turbo')}, model={unet_name}, {width}x{height}, steps={steps}, cfg={cfg})...")
        ok, prompt_id = comfy_client.queue_prompt(wf)
        if not ok:
            return GenerationResult(success=False, error=f"Failed to queue prompt: {prompt_id}")

        cb = request.progress_callback or _IMAGE_PROGRESS_CALLBACK
        ok, history = comfy_client.wait_for_prompt(prompt_id, timeout=600, progress_callback=cb)
        if not ok:
            return GenerationResult(success=False, error=f"Execution error or timeout: {history}")

        outputs = history.get("outputs", {})
        images = outputs.get("9", {}).get("images", [])
        if not images:
            return GenerationResult(success=False, error="ComfyUI completed but no output image returned")

        first_img = images[0]
        raw_bytes = comfy_client.download_output_file(
            filename=first_img["filename"],
            subfolder=first_img.get("subfolder", ""),
            file_type=first_img.get("type", "output")
        )

        save_filename = request.custom_filename or f"{run_prefix}-final.png"
        p_save = Path(save_filename)
        out_dir = Path(config.OUTPUT_IMG_DIR) if config.OUTPUT_IMG_DIR else Path(config.get_temp_dir())
        final_path = (p_save if p_save.is_absolute() else (out_dir / p_save)).resolve().as_posix()

        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        with open(final_path, "wb") as f:
            f.write(raw_bytes)

        meta = {
            "engine": "krea2",
            "service": "comfyui",
            "profile": comps.get("name", "turbo"),
            "mode": "inpaint" if request.is_inpaint else ("img2img" if request.is_img2img else "txt2img"),
            "model": unet_name,
            "width": width,
            "height": height,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler": sampler_name,
            "scheduler": scheduler
        }
        if request.is_img2img:
            meta["source_image_path"] = request.image_path
            meta["denoise"] = float(request.denoise)
        if request.is_inpaint:
            meta["mask_path"] = request.mask_path
        if request.fit:
            meta["fit"] = request.fit

        return GenerationResult(success=True, image_path=final_path, file_path=final_path, metadata=meta)
