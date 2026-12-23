#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Video Generators for media_mcp.
Polymorphic strategy implementations for Wan 2.2 Fast (4-step LoRA), Wan 2.2 Full (20-step UNet),
and LTX-2.3 22B with True 5D Latent Prefix Locking and Restoration.
"""

from __future__ import annotations
import sys
import time
import uuid
import datetime
import shutil
import random
from pathlib import Path
from typing import Any, Dict, Optional, List

from .. import config
from .. import comfy_client
from .. import discovery
from .. import lora_inspector
from .base import normalize_lora_name, get_lora_strength, BaseGenerator, VideoRequest, GenerationResult, snap_to_16, snap_to_32, snap_to_step


def log(msg: str):
    sys.stderr.write(f"[video-generators] {msg}\n")
    sys.stderr.flush()


class BaseVideoGenerator(BaseGenerator):
    """Abstract base class for video generators."""

    kind = "video"
    temporal_stride: int = 4
    spatial_stride: int = 16
    default_fps: int = 16
    supports_latent_prefix: bool = True  # False: blocks chain only through the 1-frame tail image
    max_frames: int = 97
    native_horizon_frames: int = 81
    default_sampler: str = "euler"
    default_cfg: float = 1.0
    default_steps: int = 30

    @classmethod
    def chains_through_latents(cls, settings: Optional[Dict[str, Any]] = None) -> bool:
        """True when consecutive blocks can chain through saved tail latents (overlap > 0)."""
        return bool(cls.supports_latent_prefix)

    @classmethod
    def get_samplers(cls, model: str = "") -> List[str]:
        return [cls.default_sampler]

    @classmethod
    def get_max_duration(cls, fps: Optional[int] = None) -> float:
        """Calculates maximum block duration in seconds based on fps."""
        effective_fps = int(fps or cls.default_fps)
        return (cls.max_frames - 1) / effective_fps

    def metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "temporal_stride": self.temporal_stride,
            "spatial_stride": self.spatial_stride,
            "default_fps": self.default_fps,
            "max_frames": self.max_frames,
            "native_horizon_frames": self.native_horizon_frames,
            "settings": dict(self.settings)
        }

    @staticmethod
    def _is_output_stable(path: str, settle_seconds: float = 2.0) -> bool:
        """True if the file size is non-zero and unchanged over a short interval (not still being written)."""
        try:
            size_a = Path(path).stat().st_size
            time.sleep(settle_seconds)
            size_b = Path(path).stat().st_size
            return size_a > 0 and size_a == size_b
        except OSError:
            return False

    def _locate_direct_output(self, prefix_match: str, ext: str, exclude_prefix: Optional[str] = None, subfolder: str = "") -> Optional[str]:
        """Checks COMFY_OUTPUT_DIR (optionally one named subfolder, e.g. 'latents') directly without recursive os.walk."""
        out_dir = config.COMFY_OUTPUT_DIR
        if not out_dir or not Path(out_dir).is_dir():
            return None
        scan_dir = Path(out_dir) / subfolder if subfolder else Path(out_dir)
        if not scan_dir.is_dir():
            return None
        try:
            for entry in scan_dir.iterdir():
                if not entry.is_file():
                    continue
                name = entry.name
                if name.startswith(prefix_match) and name.endswith(ext):
                    if exclude_prefix and name.startswith(exclude_prefix):
                        continue
                    return entry.resolve().as_posix()
        except Exception:
            pass
        return None

    def _execute_comfy_workflow(
        self,
        wf: Dict[str, Any],
        prefix_str: str,
        out_video_name: str,
        save_tail_latent: bool = False,
        save_tail_image: bool = False,
        progress_callback: Optional[Any] = None
    ) -> GenerationResult:
        """
        Submits workflow to ComfyUI, waits for completion, and extracts
        the core video, optional tail latent, and optional tail image.
        """
        log(f"Submitting {self.name} workflow (prefix={prefix_str})...")
        ok, prompt_id = comfy_client.queue_prompt(wf)
        if not ok:
            return GenerationResult(success=False, error=prompt_id)

        ok, history = comfy_client.wait_for_prompt(prompt_id, timeout=1800, progress_callback=progress_callback)
        outputs = {}
        if ok:
            outputs = history.get("outputs", {})
        else:
            err_text = history.get("error", str(history)) if isinstance(history, dict) else str(history)
            # Disk fallback is ONLY legitimate when ComfyUI's HTTP loop went silent (heavy compute): the render may
            # have finished anyway. After an interrupt / timeout / execution error the prompt was cancelled or failed,
            # so any matching file is partial or stale and must never be accepted.
            if not (isinstance(history, dict) and history.get("unresponsive")):
                return GenerationResult(success=False, error=err_text)
            found_fallback = self._locate_direct_output(
                prefix_match=prefix_str,
                ext=".mp4",
                exclude_prefix=f"{prefix_str}-tail"
            )
            if found_fallback and Path(found_fallback).is_file() and self._is_output_stable(found_fallback):
                log(f"ComfyUI HTTP monitoring returned non-ok ({err_text}), but a finished MP4 output file was found on disk: {found_fallback}")
                if save_tail_latent and not self._locate_direct_output(prefix_match=f"{prefix_str}-tail", ext=".latent", subfolder="latents") \
                        and not self._locate_direct_output(prefix_match=f"{prefix_str}-tail", ext=".latent"):
                    return GenerationResult(
                        success=False,
                        error=f"{err_text} (video found on disk, but the required tail latent is missing; refusing to break latent chaining silently)"
                    )
            else:
                return GenerationResult(success=False, error=err_text)
        temp_dir = config.get_temp_dir()

        # 1. Locate core video
        save_video_out = outputs.get("save_video", {})
        videos = save_video_out.get("videos", []) or save_video_out.get("gifs", []) or save_video_out.get("images", [])

        found_local_file = None
        if videos:
            fn = videos[0]["filename"]
            sub = videos[0].get("subfolder", "")
            found_local_file = comfy_client.find_comfy_output_file(fn, sub)

        if not found_local_file:
            found_local_file = self._locate_direct_output(
                prefix_match=prefix_str,
                ext=".mp4",
                exclude_prefix=f"{prefix_str}-tail"
            )

        out_file = (Path(temp_dir) / out_video_name).resolve().as_posix()
        if found_local_file and Path(found_local_file).is_file():
            shutil.copy2(found_local_file, out_file)
        elif videos:
            fn = videos[0]["filename"]
            sub = videos[0].get("subfolder", "")
            raw_bytes = comfy_client.download_output_file(filename=fn, subfolder=sub)
            with open(out_file, "wb") as f:
                f.write(raw_bytes)
        else:
            return GenerationResult(success=False, error=f"{self.name} completed but output mp4 file could not be located")

        # 2. Locate tail latent (if requested)
        out_tail_latent_path: Optional[str] = None
        if save_tail_latent:
            save_tail_out = outputs.get("save_tail_latent", {})
            saved_latents = save_tail_out.get("latents", [])
            found_latent = None
            if saved_latents:
                fn = saved_latents[0].get("filename")
                sub = saved_latents[0].get("subfolder", "")
                found_latent = comfy_client.find_comfy_output_file(fn, sub)
            if not found_latent:
                found_latent = (
                    self._locate_direct_output(prefix_match=f"{prefix_str}-tail", ext=".latent", subfolder="latents")
                    or self._locate_direct_output(prefix_match=f"{prefix_str}-tail", ext=".latent")
                )
            if found_latent and Path(found_latent).is_file():
                out_tail_latent_path = (Path(temp_dir) / f"{prefix_str}-tail.latent").resolve().as_posix()
                shutil.copy2(found_latent, out_tail_latent_path)
                log(f"Successfully captured tail latent: {Path(out_tail_latent_path).name}")
            else:
                log(f"Warning: Tail latent output file not found for {prefix_str}")

        # 3. Locate tail image (if requested)
        out_tail_image_path: Optional[str] = None
        if save_tail_image:
            save_tail_img_out = outputs.get("save_tail_image", {})
            saved_images = save_tail_img_out.get("images", [])
            found_tail_img = None
            if saved_images:
                fn = saved_images[0].get("filename")
                sub = saved_images[0].get("subfolder", "")
                found_tail_img = comfy_client.find_comfy_output_file(fn, sub)
            if not found_tail_img:
                found_tail_img = self._locate_direct_output(prefix_match=f"{prefix_str}-tail", ext=".png")

            if found_tail_img and Path(found_tail_img).is_file():
                out_tail_image_path = (Path(temp_dir) / f"{prefix_str}-tail.png").resolve().as_posix()
                shutil.copy2(found_tail_img, out_tail_image_path)
                log(f"Successfully captured pristine tail image from workflow: {Path(out_tail_image_path).name}")
            else:
                log(f"Warning: Tail image output file not found for {prefix_str}")

        return GenerationResult(
            success=True,
            file_path=out_file,
            tail_latent_path=out_tail_latent_path,
            tail_image_path=out_tail_image_path,
            metadata={"name": self.name, "prefix": prefix_str}
        )


class BaseWanVideoGenerator(BaseVideoGenerator):
    """
    Common Wan 2.2 base implementing VAE, CLIP, conditioning, latent chaining,
    user LoRA chaining, and core/tail slicing via native ComfyUI nodes.
    """

    engine_id = "wan"
    family = "wan"
    temporal_stride = 4
    spatial_stride = 16
    default_fps = 16
    max_frames = 97
    native_horizon_frames = 81

    @classmethod
    def resolve_components(
        cls,
        model_name: str,
        header: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        comps = {
            "text_encoder": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "vae": "wan_2.1_vae.safetensors",
            "shift": 5.0,
            # wan-fast: 4-step Lightx2v distillation LoRAs, one per noise stage
            "fast_lora_high": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "fast_lora_low": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            "fast_lora_strength": 1.0,
        }
        if settings:
            for k in ("text_encoder", "vae", "shift", "fast_lora_high", "fast_lora_low", "fast_lora_strength"):
                if k in settings and settings[k] is not None:
                    comps[k] = settings[k]
        return comps

    @classmethod
    def matches_model(cls, header: Dict[str, Any], filename: str = "") -> bool:
        fn_lower = Path(filename).name.lower() if filename else ""
        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()

        if any(x in fn_lower for x in ("wan", "wan2.1", "wan2.2", "lightx2v")):
            return True
        if "wan" in arch_meta:
            return True

        tensor_keys = [k for k in header.keys() if k != "__metadata__"] if isinstance(header, dict) else []
        if tensor_keys:
            sample_keys = " ".join(tensor_keys[:200]).lower()
            if "cross_attn.k_img" in sample_keys or ("patch_embedding.weight" in sample_keys and "blocks.0.self_attn" in sample_keys):
                return True
            p_embed = header.get("patch_embedding.weight") or header.get("model.diffusion_model.patch_embedding.weight")
            if isinstance(p_embed, dict) and isinstance(p_embed.get("shape"), list) and len(p_embed["shape"]) == 5:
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

        if any(x in base_ver for x in ("wan", "wan2.1", "wan2.2", "lightx2v")) or any(x in fn_lower for x in ("wan", "wan2.1", "wan2.2", "lightx2v")):
            return True

        if header and isinstance(header, dict):
            tensor_keys = [k for k in header.keys() if k != "__metadata__"]
            sample = " ".join(tensor_keys[:120]).lower()
            if "cross_attn_k_img" in sample or "cross_attn.k_img" in sample or ("blocks_0_self_attn" in sample and "blocks_0_cross_attn" in sample):
                return True
        return False

    def _build_wan_graph(
        self,
        request: VideoRequest,
        high_source: list,
        low_source: list,
        actual_steps: int,
        split_step: int,
        actual_cfg: float,
        prefix_str: str,
        out_video_name: str
    ) -> Dict[str, Any]:
        width = self.snap_dim(request.width or self.settings.get("width", 832), default=832)
        height = self.snap_dim(request.height or self.settings.get("height", 480), default=480)
        num_frames = request.num_frames
        fps = request.fps or self.settings.get("fps", 16)
        seed = random.randint(1, 1_000_000_000) if request.seed in (-1, None) else int(request.seed)

        model_bundle = str(
            request.model or self.settings.get("model") or self.settings.get("checkpoint") or ""
        ).strip()
        if not model_bundle:
            raise ValueError("Parameter 'model' is required for Wan video generation.")

        unet_high_name, unet_low_name = discovery.resolve_wan_model_bundle(model_bundle)
        if self.settings.get("checkpoint_low") or self.settings.get("model_low"):
            unet_low_name = str(self.settings.get("checkpoint_low") or self.settings.get("model_low"))

        weight_dtype = str(request.weight_dtype or self.settings.get("weight_dtype") or "default").strip()

        wf: Dict[str, Any] = {
            "clip_loader": {
                "inputs": {
                    "clip_name": self.settings.get("text_encoder", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
                    "type": "wan",
                    "device": "default"
                },
                "class_type": "CLIPLoader"
            },
            "vae_loader": {
                "inputs": {
                    "vae_name": self.settings.get("vae", "wan_2.1_vae.safetensors")
                },
                "class_type": "VAELoader"
            },
            "unet_high": {
                "inputs": {
                    "unet_name": unet_high_name,
                    "weight_dtype": weight_dtype
                },
                "class_type": "UNETLoader"
            },
            "unet_low": {
                "inputs": {
                    "unet_name": unet_low_name,
                    "weight_dtype": weight_dtype
                },
                "class_type": "UNETLoader"
            },
            "positive_cond": {
                "inputs": {
                    "clip": ["clip_loader", 0],
                    "text": request.prompt
                },
                "class_type": "CLIPTextEncode"
            },
            "negative_cond": {
                "inputs": {
                    "clip": ["clip_loader", 0],
                    "text": request.negative_prompt or "blurry, jitter, static, low quality, deformed, extra limbs, bad anatomy, text, watermark"
                },
                "class_type": "CLIPTextEncode"
            }
        }

        # Chain user-specified LoRAs onto both high_source and low_source branches
        loras_list: List[Dict[str, Any]] = request.loras if request.loras is not None else (self.settings.get("loras") or [])
        for idx, lora_entry in enumerate(loras_list):
            if not isinstance(lora_entry, dict):
                continue
            l_name = str(lora_entry.get("name") or "").strip()
            l_strength = get_lora_strength(lora_entry, 0.8)
            if l_name and l_name.lower() not in ("none", "disabled", "false", ""):
                lora_fn = normalize_lora_name(l_name)
                h_key = f"user_lora_high_{idx}"
                l_key = f"user_lora_low_{idx}"
                wf[h_key] = {
                    "inputs": {
                        "model": high_source,
                        "lora_name": lora_fn,
                        "strength_model": l_strength
                    },
                    "class_type": "LoraLoaderModelOnly"
                }
                wf[l_key] = {
                    "inputs": {
                        "model": low_source,
                        "lora_name": lora_fn,
                        "strength_model": l_strength
                    },
                    "class_type": "LoraLoaderModelOnly"
                }
                high_source = [h_key, 0]
                low_source = [l_key, 0]

        shift = float(self.resolve_components(str(request.model or ""), settings=self.settings)["shift"])
        wf["sampling_high"] = {
            "inputs": {
                "model": high_source,
                "shift": shift
            },
            "class_type": "ModelSamplingSD3"
        }
        wf["sampling_low"] = {
            "inputs": {
                "model": low_source,
                "shift": shift
            },
            "class_type": "ModelSamplingSD3"
        }

        # Conditioning Setup
        end_img_node = None
        if request.end_image_path and Path(request.end_image_path).is_file():
            end_fn = comfy_client.upload_file_to_comfy(
                request.end_image_path,
                run_prefix=prefix_str,
                suffix="end"
            )
            wf["end_image"] = {"inputs": {"image": end_fn, "upload": "image"}, "class_type": "LoadImage"}
            end_img_node = ["end_image", 0]
            log(f"Configuring Wan end_image conditioning: {end_fn}")

        if request.prefix_latent_path and Path(request.prefix_latent_path).is_file():
            pref_filename = Path(request.prefix_latent_path).name
            prefix_fn = comfy_client.upload_file_to_comfy(
                request.prefix_latent_path,
                custom_filename=pref_filename,
                run_prefix=prefix_str,
                suffix="prefix"
            )
            log(f"Configuring DIRECT LATENT PREFIX via WanLatentPrefixToVideo: {prefix_fn}")
            wf["load_prefix_latent"] = {
                "inputs": {"latent": prefix_fn},
                "class_type": "LoadLatent"
            }
            wan_cond_inputs = {
                "positive": ["positive_cond", 0],
                "negative": ["negative_cond", 0],
                "vae": ["vae_loader", 0],
                "prefix_latent": ["load_prefix_latent", 0],
                "width": width,
                "height": height,
                "length": num_frames,
                "batch_size": 1
            }
            if end_img_node:
                wan_cond_inputs["end_image"] = end_img_node
            wf["wan_conditioning"] = {
                "inputs": wan_cond_inputs,
                "class_type": "WanLatentPrefixToVideo"
            }
        elif request.image_path and Path(request.image_path).is_file():
            img_fn = comfy_client.upload_file_to_comfy(
                request.image_path,
                run_prefix=prefix_str,
                suffix="anchor"
            )
            wf["start_image"] = {"inputs": {"image": img_fn, "upload": "image"}, "class_type": "LoadImage"}
            if end_img_node:
                wf["wan_conditioning"] = {
                    "inputs": {
                        "positive": ["positive_cond", 0],
                        "negative": ["negative_cond", 0],
                        "vae": ["vae_loader", 0],
                        "start_image": ["start_image", 0],
                        "end_image": end_img_node,
                        "width": width,
                        "height": height,
                        "length": num_frames,
                        "batch_size": 1
                    },
                    "class_type": "WanFirstLastFrameToVideo"
                }
            else:
                wf["wan_conditioning"] = {
                    "inputs": {
                        "positive": ["positive_cond", 0],
                        "negative": ["negative_cond", 0],
                        "vae": ["vae_loader", 0],
                        "start_image": ["start_image", 0],
                        "width": width,
                        "height": height,
                        "length": num_frames,
                        "batch_size": 1
                    },
                    "class_type": "WanImageToVideo"
                }
        else:
            raise ValueError(f"No valid start input provided for Wan video generator: {request.image_path}")

        cond_positive = ["wan_conditioning", 0]
        cond_negative = ["wan_conditioning", 1]
        latent_input = ["wan_conditioning", 2]

        model_high = ["sampling_high", 0]
        model_low = ["sampling_low", 0]
        stage2_latent_input = ["sampler_stage1", 0]
        latent_for_decode = ["sampler_stage2", 0]

        if request.prefix_latent_path and Path(request.prefix_latent_path).is_file():
            ramp_l = getattr(request, "ramp_latents", 3)
            ramp_l = 3 if ramp_l is None else int(ramp_l)
            min_c = getattr(request, "min_cfg", 1.0)
            min_c = 1.0 if min_c is None else float(min_c)

            t_latents = ((num_frames - 1) // 4) + 1
            k_lat = lora_inspector.read_latent_temporal_frames(request.prefix_latent_path, default=0)
            if k_lat <= 0:
                pref_px = max(1, int(request.prefix_frames or 17))
                k_lat = max(1, ((pref_px - 1) // 4) + 1)
            k_lat = min(k_lat, t_latents)
            core_lat = t_latents - k_lat

            log(
                f"Enabling WanLatentPrefixLock (Option B): ramp_latents={ramp_l}, min_cfg={min_c}, "
                f"k_lat={k_lat}, core_lat={core_lat} + Stage1/Stage2 Latent AdaIN + WanLatentPrefixRestore"
            )
            wf["prefix_lock_stage1"] = {
                "inputs": {
                    "model": model_high,
                    "prefix_latent": ["load_prefix_latent", 0],
                    "ramp_latents": ramp_l,
                    "min_cfg": min_c,
                },
                "class_type": "WanLatentPrefixLock"
            }
            wf["prefix_lock_stage2"] = {
                "inputs": {
                    "model": model_low,
                    "prefix_latent": ["load_prefix_latent", 0],
                    "ramp_latents": ramp_l,
                    "min_cfg": min_c,
                },
                "class_type": "WanLatentPrefixLock"
            }
            model_high = ["prefix_lock_stage1", 0]
            model_low = ["prefix_lock_stage2", 0]

            if core_lat > 0:
                # 1. Mid-diffusion (Stage 1 -> Stage 2) per-channel AdaIN at noise level sigma(split_step)
                # Eliminates channel mean shift (-1.17/+1.01) injected by High-Noise Lightx2v LoRA before Low-Noise UNet runs
                wf["stage1_cut_prefix"] = {
                    "inputs": {
                        "samples": ["sampler_stage1", 0],
                        "dim": "t",
                        "index": 0,
                        "amount": int(k_lat)
                    },
                    "class_type": "LatentCut"
                }
                wf["stage1_cut_core"] = {
                    "inputs": {
                        "samples": ["sampler_stage1", 0],
                        "dim": "t",
                        "index": int(k_lat),
                        "amount": int(core_lat)
                    },
                    "class_type": "LatentCut"
                }
                wf["stage1_adain_core"] = {
                    "inputs": {
                        "latents": ["stage1_cut_core", 0],
                        "reference": ["stage1_cut_prefix", 0],
                        "factor": 1.0
                    },
                    "class_type": "LTXVAdainLatent"
                }
                wf["stage1_restored"] = {
                    "inputs": {
                        "samples1": ["stage1_cut_prefix", 0],
                        "samples2": ["stage1_adain_core", 0],
                        "dim": "t"
                    },
                    "class_type": "LatentConcat"
                }
                stage2_latent_input = ["stage1_restored", 0]

                # 2. Post-diffusion (Stage 2 -> VAEDecode) per-channel AdaIN against pristine prefix_latent
                wf["stage2_cut_core"] = {
                    "inputs": {
                        "samples": ["sampler_stage2", 0],
                        "dim": "t",
                        "index": int(k_lat),
                        "amount": int(core_lat)
                    },
                    "class_type": "LatentCut"
                }
                wf["stage2_adain_core"] = {
                    "inputs": {
                        "latents": ["stage2_cut_core", 0],
                        "reference": ["load_prefix_latent", 0],
                        "factor": 1.0
                    },
                    "class_type": "LTXVAdainLatent"
                }
                wf["stage2_concat"] = {
                    "inputs": {
                        "samples1": ["load_prefix_latent", 0],
                        "samples2": ["stage2_adain_core", 0],
                        "dim": "t"
                    },
                    "class_type": "LatentConcat"
                }
                restore_samples_input = ["stage2_concat", 0]
            else:
                restore_samples_input = ["sampler_stage2", 0]

            wf["prefix_latent_restore"] = {
                "inputs": {
                    "samples": restore_samples_input,
                    "prefix_latent": ["load_prefix_latent", 0],
                },
                "class_type": "WanLatentPrefixRestore"
            }
            latent_for_decode = ["prefix_latent_restore", 0]

        wf.update({
            "sampler_stage1": {
                "inputs": {
                    "model": model_high,
                    "positive": cond_positive,
                    "negative": cond_negative,
                    "latent_image": latent_input,
                    "add_noise": "enable",
                    "noise_seed": seed,
                    "steps": actual_steps,
                    "cfg": actual_cfg,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "start_at_step": 0,
                    "end_at_step": split_step,
                    "return_with_leftover_noise": "enable"
                },
                "class_type": "KSamplerAdvanced"
            },
            "sampler_stage2": {
                "inputs": {
                    "model": model_low,
                    "positive": cond_positive,
                    "negative": cond_negative,
                    "latent_image": stage2_latent_input,
                    "add_noise": "disable",
                    "noise_seed": seed,
                    "steps": actual_steps,
                    "cfg": actual_cfg,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "start_at_step": split_step,
                    "end_at_step": actual_steps,
                    "return_with_leftover_noise": "disable"
                },
                "class_type": "KSamplerAdvanced"
            },
            "vae_decode": {
                "inputs": {
                    "samples": latent_for_decode,
                    "vae": ["vae_loader", 0]
                },
                "class_type": "VAEDecode"
            }
        })

        slice_batch_idx = int(request.prefix_frames) if request.prefix_frames > 0 else 0
        if request.core_frames is not None and request.core_frames < num_frames:
            wf["slice_core"] = {
                "inputs": {
                    "image": ["vae_decode", 0],
                    "batch_index": int(slice_batch_idx),
                    "length": int(request.core_frames)
                },
                "class_type": "ImageFromBatch"
            }
            video_images_input = ["slice_core", 0]
            log(f"Configured ComfyUI ImageFromBatch core: start={slice_batch_idx}, length={request.core_frames}")
        else:
            video_images_input = ["vae_decode", 0]

        # Post-core processing: VFI frame interpolation and/or spatial upscale
        fps_mult = max(1, int(request.fps_multiplier or self.settings.get("fps_multiplier", 1)))
        size_mult = float(request.size_multiplier if request.size_multiplier is not None else self.settings.get("size_multiplier", 1.0))
        final_fps = int(round(fps * fps_mult))

        if fps_mult > 1:
            wf["vfi_core"] = {
                "inputs": {
                    "ckpt_name": "rife47.pth",
                    "frames": video_images_input,
                    "clear_cache_after_n_frames": 10,
                    "multiplier": fps_mult,
                    "fast_mode": True,
                    "ensemble": True,
                    "scale_factor": 1.0,
                    "dtype": "float32",
                    "torch_compile": False,
                    "batch_size": 1
                },
                "class_type": "RIFE VFI"
            }
            video_images_input = ["vfi_core", 0]
            log(f"Configured RIFE VFI frame interpolation: multiplier={fps_mult} ({fps}fps -> {final_fps}fps)")

        if size_mult > 1.0:
            target_w, target_h = self.snap_dimensions(int(round(width * size_mult)), int(round(height * size_mult)))
            wf["scale_core"] = {
                "inputs": {
                    "image": video_images_input,
                    "upscale_method": "lanczos",
                    "width": target_w,
                    "height": target_h,
                    "crop": "disabled"
                },
                "class_type": "ImageScale"
            }
            video_images_input = ["scale_core", 0]
            log(f"Configured ImageScale (lanczos): {width}x{height} -> {target_w}x{target_h} (scale={size_mult})")

        wf.update({
            "create_video": {
                "inputs": {
                    "images": video_images_input,
                    "fps": final_fps
                },
                "class_type": "CreateVideo"
            },
            "save_video": {
                "inputs": {
                    "video": ["create_video", 0],
                    "filename_prefix": prefix_str,
                    "format": "mp4",
                    "codec": "h264"
                },
                "class_type": "SaveVideo"
            }
        })

        if request.save_tail and request.tail_frames > 0:
            wf["cut_tail_latent"] = {
                "inputs": {
                    "samples": latent_for_decode,
                    "dim": "t",
                    "index": -int(request.tail_frames),
                    "amount": int(request.tail_frames)
                },
                "class_type": "LatentCut"
            }
            wf["save_tail_latent"] = {
                "inputs": {
                    "samples": ["cut_tail_latent", 0],
                    "filename_prefix": f"{prefix_str}-tail"
                },
                "class_type": "SaveLatent"
            }
            log(f"Configured native LatentCut (dim=t, amount={request.tail_frames}) + SaveLatent: prefix={prefix_str}-tail")

        if request.save_tail_image:
            wf["slice_tail_image"] = {
                "inputs": {
                    "image": ["vae_decode", 0],
                    "batch_index": int(num_frames - 1),
                    "length": 1
                },
                "class_type": "ImageFromBatch"
            }
            wf["save_tail_image"] = {
                "inputs": {
                    "images": ["slice_tail_image", 0],
                    "filename_prefix": f"{prefix_str}-tail"
                },
                "class_type": "SaveImage"
            }
            log(f"Configured ComfyUI ImageFromBatch (last frame {num_frames - 1}) + SaveImage: prefix={prefix_str}-tail")

        return wf


class WanFastVideoGenerator(BaseWanVideoGenerator):
    """
    Wan 2.2 Fast Mode Generator.
    Uses 4-step Lightx2v distillation LoRAs, CFG 1.0, 4 steps (split 2/2).
    """

    def generate(self, request: VideoRequest) -> GenerationResult:
        actual_steps = int(request.steps or self.settings.get("steps", 4))
        actual_cfg = float(request.cfg if request.cfg is not None else self.settings.get("cfg", 1.0))

        # Wan Guard: 4-step consistency LoRA (Lightx2v) cannot be over-sampled with high steps/CFG
        # without extreme latent variance explosion. Auto-route to wan-full (pure UNet) if requested.
        if actual_steps > 8 or actual_cfg > 2.0:
            log(
                f"Wan Guard: 'wan-fast' uses 4-step consistency LoRA (Lightx2v), strictly designed for 4 steps and CFG 1.0. "
                f"Requested steps={actual_steps}, cfg={actual_cfg} would cause severe latent variance explosion and burned output. "
                f"Auto-routing request to 'wan-full' (pure UNet) generator to safely fulfill requested steps and CFG."
            )
            full_gen = WanFullVideoGenerator(name="wan-full", settings=self.settings)
            return full_gen.generate(request)

        split_step = max(1, actual_steps // 2)

        if request.out_video_name:
            out_video_name = request.out_video_name
        else:
            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            req_hash = uuid.uuid4().hex[:6]
            out_video_name = f"{timestamp}-{req_hash}-wan-fast.mp4"
        clean_base = Path(out_video_name).stem
        if clean_base.endswith("-core"):
            clean_base = clean_base[:-5]
        prefix_str = request.run_prefix or clean_base

        log(f"Configuring Wan 2.2 FAST MODE: 4-steps distillation LoRA, CFG {actual_cfg}, {actual_steps} steps (split @ {split_step})")

        wan_comps = self.resolve_components(str(request.model or ""), settings=self.settings)
        high_lora = {
            "inputs": {
                "model": ["unet_high", 0],
                "lora_name": wan_comps["fast_lora_high"],
                "strength_model": float(wan_comps["fast_lora_strength"])
            },
            "class_type": "LoraLoaderModelOnly"
        }
        low_lora = {
            "inputs": {
                "model": ["unet_low", 0],
                "lora_name": wan_comps["fast_lora_low"],
                "strength_model": float(wan_comps["fast_lora_strength"])
            },
            "class_type": "LoraLoaderModelOnly"
        }

        wf = self._build_wan_graph(
            request=request,
            high_source=["lora_high", 0],
            low_source=["lora_low", 0],
            actual_steps=actual_steps,
            split_step=split_step,
            actual_cfg=actual_cfg,
            prefix_str=prefix_str,
            out_video_name=out_video_name
        )
        wf["lora_high"] = high_lora
        wf["lora_low"] = low_lora

        return self._execute_comfy_workflow(
            wf=wf,
            prefix_str=prefix_str,
            out_video_name=out_video_name,
            save_tail_latent=(request.save_tail and request.tail_frames > 0),
            save_tail_image=request.save_tail_image,
            progress_callback=request.progress_callback
        )


class WanFullVideoGenerator(BaseWanVideoGenerator):
    """
    Wan 2.2 Full Sampling Mode Generator.
    Uses pure High and Low Noise UNets with NO distillation LoRAs.
    Default 20 steps (split 10/10), CFG 5.0.
    """

    def generate(self, request: VideoRequest) -> GenerationResult:
        actual_steps = int(request.steps or self.settings.get("steps", 20))
        actual_cfg = float(request.cfg if request.cfg is not None else self.settings.get("cfg", 5.0))
        split_step = max(1, int(round(actual_steps * 0.5)))

        if request.out_video_name:
            out_video_name = request.out_video_name
        else:
            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            req_hash = uuid.uuid4().hex[:6]
            out_video_name = f"{timestamp}-{req_hash}-wan-full.mp4"
        clean_base = Path(out_video_name).stem
        if clean_base.endswith("-core"):
            clean_base = clean_base[:-5]
        prefix_str = request.run_prefix or clean_base

        log(f"Configuring Wan 2.2 FULL SAMPLING MODE: Direct High/Low Noise UNets, CFG {actual_cfg}, {actual_steps} steps (split @ {split_step})")

        wf = self._build_wan_graph(
            request=request,
            high_source=["unet_high", 0],
            low_source=["unet_low", 0],
            actual_steps=actual_steps,
            split_step=split_step,
            actual_cfg=actual_cfg,
            prefix_str=prefix_str,
            out_video_name=out_video_name
        )

        return self._execute_comfy_workflow(
            wf=wf,
            prefix_str=prefix_str,
            out_video_name=out_video_name,
            save_tail_latent=(request.save_tail and request.tail_frames > 0),
            save_tail_image=request.save_tail_image,
            progress_callback=request.progress_callback
        )


class LtxVideoGenerator(BaseVideoGenerator):
    """
    LTX-2.3 22B image-to-video via ComfyUI, built after the proven two-pass recipe of the audio_to_video project:
      pass 1  half resolution, distilled acceleration LoRA (0.7), cfg 1, LTXVScheduler, audio+video latent;
      upscale LTXVLatentUpsampler x2, start image pinned again (LTXVImgToVideoInplace, strength 0.9);
      pass 2  refinement with explicit sigmas (gradient_estimation), then VAEDecode.
    The start image is fitted, lifted to a long edge and compressed with LTXVPreprocess before pinning.
    The workflow is chosen per block (setting `passes`, unset = auto): a block that takes or saves a tail latent
    (overlap > 0) runs a single full-resolution pass (no upscaler, no refinement), because the latent chain needs
    full-size latents: the previous tail latent is pinned in the canvas (LTXLatentPrefixToVideo) and the colours are
    aligned afterwards (LTXVAdainLatent). Every other block runs the two-pass recipe and chains through the 1-frame
    tail image (overlap = 0). `passes: 2` forbids latent chaining, `passes: 1` forces the single pass everywhere.
    All recipe values are profile defaults in resolve_components() and can be overridden through settings.
    """

    engine_id = "ltx"
    family = "ltx"
    temporal_stride = 8
    spatial_stride = 64  # pass 1 runs at half size on the 32-px latent grid, so the final size is a multiple of 64
    supports_latent_prefix = True  # in single-pass mode only: see chains_through_latents()
    default_fps = 24
    max_frames = 385
    native_horizon_frames = 257

    @classmethod
    def resolve_components(
        cls,
        model_name: str,
        header: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        comps = {
            "text_encoder": "gemma_3_12B_it.safetensors",
            "text_encoder_projection": "ltx-2-3-22b-text_encoder.safetensors",
            "vae": "ltx-2-3-22b-VAE.safetensors",
            "audio_vae": "ltx-2-3-22b-audio_vae.safetensors",
            "upscaler": "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
            "lora_name": "ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors",
            "lora_strength": 0.7,
            "steps": 25,
            "cfg": 1.0,
            "sampler": "euler_ancestral",
            "max_shift": 2.5,
            "base_shift": 1.0,
            "terminal": 0.1,
            "refine_cfg": 1.0,
            "refine_sampler": "gradient_estimation",
            "refine_sigmas": "0.909375, 0.725, 0.421875, 0.0",
            "guide_strength": 0.9,
            "end_guide_strength": 0.7,
            "img_compression": 33,
            "start_image_longer_edge": 1538,
            "passes": None,  # None = auto (single pass only for blocks that chain through latents)
            # file names used when 'model' is a short alias instead of a *.safetensors file name
            "unet_fp8": "ltx-2.3-22b-dev-fp8.safetensors",
            "unet_bf16": "ltx-2.3-22b-dev.safetensors",
            "unet_sulphur_fp8": "sulphur_dev_model_fp8mixed.safetensors",
            "unet_sulphur_bf16": "sulphur_dev_bf16_model.safetensors",
        }
        if settings:
            # 'text_encoder_proj' was the pre-0.20 spelling; keep honouring it instead of silently ignoring it
            if settings.get("text_encoder_proj") and not settings.get("text_encoder_projection"):
                comps["text_encoder_projection"] = settings["text_encoder_proj"]
            for k in list(comps):
                if k in settings and settings[k] is not None:
                    comps[k] = settings[k]
        return comps

    @classmethod
    def chains_through_latents(cls, settings: Optional[Dict[str, Any]] = None) -> bool:
        return cls.resolve_components("", settings=settings)["passes"] != 2

    @staticmethod
    def resolve_unet_name(model_setting: str, comps: Dict[str, Any]) -> str:
        """A '*.safetensors' name is used as is; a short alias ('sulphur', 'bf16', ...) maps to the profile's file names."""
        model_setting = str(model_setting or "").strip()
        m_lower = model_setting.lower()
        is_file = model_setting.endswith(".safetensors")
        if "sulphur" in m_lower or "sulfur" in m_lower:
            if is_file:
                return model_setting
            return comps["unet_sulphur_bf16"] if "bf16" in m_lower else comps["unet_sulphur_fp8"]
        if is_file:
            return model_setting
        return comps["unet_bf16"] if "bf16" in m_lower else comps["unet_fp8"]

    @classmethod
    def matches_model(cls, header: Dict[str, Any], filename: str = "") -> bool:
        fn_lower = Path(filename).name.lower() if filename else ""
        if "hunyuan" in fn_lower:
            return False

        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
        if "hunyuan" in arch_meta:
            return False

        if any(x in fn_lower for x in ("ltx", "sulphur", "sulfur")):
            return True
        if "ltx" in arch_meta:
            return True

        tensor_keys = [k for k in header.keys() if k != "__metadata__"] if isinstance(header, dict) else []
        if tensor_keys:
            if any("hunyuan" in k for k in tensor_keys):
                return False
            all_keys = " ".join(tensor_keys).lower()
            if "adaln_single" in all_keys or "patchify_proj" in all_keys or ("transformer_blocks.0.attn1" in all_keys and "caption_projection" in all_keys):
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

        if any(x in base_ver for x in ("ltx", "ltxv", "sulphur", "sulfur")) or any(x in fn_lower for x in ("ltx", "ltxv", "sulphur", "sulfur")):
            return True

        if header and isinstance(header, dict):
            tensor_keys = [k for k in header.keys() if k != "__metadata__"]
            sample = " ".join(tensor_keys[:120]).lower()
            if "adaln_single" in sample or "caption_projection" in sample or "transformer_blocks_0_attn1" in sample:
                return True
        return False

    def generate(self, request: VideoRequest) -> GenerationResult:
        comps = self.resolve_components(model_name=str(request.model or ""), settings=self.settings)
        width = self.snap_dim(request.width or self.settings.get("width", 832), default=832)
        height = self.snap_dim(request.height or self.settings.get("height", 480), default=448)
        fps = request.fps or self.settings.get("fps", 24)
        seed = random.randint(1, 1_000_000_000) if request.seed in (-1, None) else int(request.seed)
        refine_seed = random.randint(1, 1_000_000_000) if request.seed in (-1, None) else int(request.seed) + 1
        steps = int(request.steps or comps["steps"])
        cfg = float(request.cfg if request.cfg is not None else comps["cfg"])
        num_frames = request.num_frames

        has_prefix_latent = bool(request.prefix_latent_path and Path(str(request.prefix_latent_path)).is_file())
        passes = comps["passes"]
        chains_latents = bool(request.prefix_latent_path) or bool(request.save_tail and request.tail_frames > 0)
        if request.prefix_latent_path and passes is not None and int(passes) == 2:
            return GenerationResult(
                success=False,
                error="LTX with 'passes': 2 cannot chain through latents; remove 'passes' (auto) or set 1, or chain through the tail image (overlap = 0)."
            )
        single_pass = int(passes) == 1 if passes is not None else chains_latents

        if request.out_video_name:
            out_video_name = request.out_video_name
        else:
            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            req_hash = uuid.uuid4().hex[:6]
            out_video_name = f"{timestamp}-{req_hash}-ltx.mp4"
        clean_base = Path(out_video_name).stem
        if clean_base.endswith("-core"):
            clean_base = clean_base[:-5]
        prefix_str = request.run_prefix or clean_base

        model_setting = str(
            request.model or self.settings.get("model") or self.settings.get("checkpoint") or ""
        ).strip()
        if not model_setting:
            return GenerationResult(success=False, error="Parameter 'model' is required for LTX video generation.")

        unet_name = self.resolve_unet_name(model_setting, comps)

        if not has_prefix_latent and not (request.image_path and Path(str(request.image_path)).is_file()):
            return GenerationResult(success=False, error=f"No valid start image provided for LTX video generator: {request.image_path}")

        lora_strength = float(comps["lora_strength"])
        half_w, half_h = width // 2, height // 2  # pass 1 runs at half resolution, the spatial upscaler doubles it
        canvas_w, canvas_h = (width, height) if single_pass else (half_w, half_h)
        log(
            f"Configuring LTX {'single-pass' if single_pass else 'two-pass'} generator: UNet={unet_name}, {width}x{height} "
            f"(sampling at {canvas_w}x{canvas_h}), cfg={cfg}, steps={steps}, distilled LoRA strength={lora_strength}"
        )

        wf: Dict[str, Any] = {
            "unet_loader": {
                "inputs": {"unet_name": unet_name, "weight_dtype": str(request.weight_dtype or self.settings.get("weight_dtype") or "default").strip()},
                "class_type": "UNETLoader"
            },
            "clip_loader": {
                "inputs": {"clip_name1": comps["text_encoder"], "clip_name2": comps["text_encoder_projection"], "type": "ltxv"},
                "class_type": "DualCLIPLoader"
            },
            "vae_loader": {"inputs": {"vae_name": comps["vae"]}, "class_type": "VAELoader"},
            "audio_vae_loader": {"inputs": {"vae_name": comps["audio_vae"]}, "class_type": "VAELoader"},
            "positive_cond": {"inputs": {"clip": ["clip_loader", 0], "text": request.prompt}, "class_type": "CLIPTextEncode"},
            "negative_cond": {
                "inputs": {
                    "clip": ["clip_loader", 0],
                    "text": request.negative_prompt or "blurry, low quality, jitter, static, deformed, extra limbs, bad anatomy, text, watermark"
                },
                "class_type": "CLIPTextEncode"
            },
            "ltxv_cond": {
                "inputs": {"positive": ["positive_cond", 0], "negative": ["negative_cond", 0], "frame_rate": float(fps)},
                "class_type": "LTXVConditioning"
            },
            "empty_latent": {
                "inputs": {"width": canvas_w, "height": canvas_h, "length": num_frames, "batch_size": 1},
                "class_type": "EmptyLTXVLatentVideo"
            },
            "empty_audio": {
                "inputs": {"frames_number": num_frames, "frame_rate": int(round(fps)), "batch_size": 1, "audio_vae": ["audio_vae_loader", 0]},
                "class_type": "LTXVEmptyLatentAudio"
            }
        }

        if not single_pass:
            wf["upscaler_loader"] = {"inputs": {"model_name": comps["upscaler"]}, "class_type": "LatentUpscaleModelLoader"}

        if has_prefix_latent:
            # In-canvas latent prefix: the previous block's tail latent is pinned in the canvas (no VAE re-encode)
            pref_fn = comfy_client.upload_file_to_comfy(
                request.prefix_latent_path, custom_filename=Path(request.prefix_latent_path).name,
                run_prefix=prefix_str, suffix="prefix"
            )
            log(f"Configuring IN-CANVAS LATENT PREFIX for LTX (LTXLatentPrefixToVideo + LTXVAdainLatent): {pref_fn}")
            wf["load_prefix_latent"] = {"inputs": {"latent": pref_fn}, "class_type": "LoadLatent"}
            wf["ltx_latent_prefix"] = {
                "inputs": {"latent": ["empty_latent", 0], "prefix_latent": ["load_prefix_latent", 0], "strength": 1.0},
                "class_type": "LTXLatentPrefixToVideo"
            }
            pass1_video = ["ltx_latent_prefix", 0]
        else:
            img_fn = comfy_client.upload_file_to_comfy(str(request.image_path), run_prefix=prefix_str, suffix="anchor")
            wf.update({
                # Start image: fit to the target frame, lift to a long edge, compress like LTX training data, pin in place
                "start_image": {"inputs": {"image": img_fn, "upload": "image"}, "class_type": "LoadImage"},
                "start_fit": {
                    "inputs": {
                        "resize_type": "scale dimensions",
                        "resize_type.width": width,
                        "resize_type.height": height,
                        "resize_type.crop": "center",
                        "scale_method": "lanczos",
                        "input": ["start_image", 0]
                    },
                    "class_type": "ResizeImageMaskNode"
                },
                "start_long_edge": {
                    "inputs": {"longer_edge": int(comps["start_image_longer_edge"]), "images": ["start_fit", 0]},
                    "class_type": "ResizeImagesByLongerEdge"
                },
                "preprocess_image": {
                    "inputs": {"img_compression": int(comps["img_compression"]), "image": ["start_long_edge", 0]},
                    "class_type": "LTXVPreprocess"
                },
                "start_inplace_1": {
                    "inputs": {
                        "strength": float(comps["guide_strength"]),
                        "bypass": False,
                        "vae": ["vae_loader", 0],
                        "image": ["preprocess_image", 0],
                        "latent": ["empty_latent", 0]
                    },
                    "class_type": "LTXVImgToVideoInplace"
                }
            })
            pass1_video = ["start_inplace_1", 0]

        # Distilled acceleration LoRA first, then user LoRAs; both passes share the same patched model
        guider_model = ["unet_loader", 0]
        if lora_strength > 0:
            wf["lora_loader"] = {
                "inputs": {"model": guider_model, "lora_name": comps["lora_name"], "strength_model": lora_strength},
                "class_type": "LoraLoaderModelOnly"
            }
            guider_model = ["lora_loader", 0]
        loras_list: List[Dict[str, Any]] = request.loras if request.loras is not None else (self.settings.get("loras") or [])
        for idx, lora_entry in enumerate(loras_list):
            if not isinstance(lora_entry, dict):
                continue
            l_name = str(lora_entry.get("name") or "").strip()
            l_strength = get_lora_strength(lora_entry, 0.8)
            if l_name and l_name.lower() not in ("none", "disabled", "false", ""):
                u_key = f"user_lora_{idx}"
                wf[u_key] = {
                    "inputs": {"model": guider_model, "lora_name": normalize_lora_name(l_name), "strength_model": l_strength},
                    "class_type": "LoraLoaderModelOnly"
                }
                guider_model = [u_key, 0]

        active_positive = ["ltxv_cond", 0]
        active_negative = ["ltxv_cond", 1]

        # Optional end keyframe (pass 1 only; guide tokens are cropped before the refinement pass)
        has_end_image = bool(request.end_image_path and Path(str(request.end_image_path)).is_file())
        if has_end_image:
            end_img_fn = comfy_client.upload_file_to_comfy(str(request.end_image_path), run_prefix=prefix_str, suffix="end")
            wf["end_image"] = {"inputs": {"image": end_img_fn, "upload": "image"}, "class_type": "LoadImage"}
            wf["preprocess_end_image"] = {
                "inputs": {"img_compression": int(comps["img_compression"]), "image": ["end_image", 0]},
                "class_type": "LTXVPreprocess"
            }
            wf["ltx_end_guide"] = {
                "inputs": {
                    "positive": active_positive, "negative": active_negative, "vae": ["vae_loader", 0],
                    "latent": pass1_video, "image": ["preprocess_end_image", 0],
                    "frame_idx": -1, "strength": float(comps["end_guide_strength"])
                },
                "class_type": "LTXVAddGuide"
            }
            active_positive = ["ltx_end_guide", 0]
            active_negative = ["ltx_end_guide", 1]
            pass1_video = ["ltx_end_guide", 2]
            log(f"Configured LTX end_image guide (frame_idx=-1, strength={comps['end_guide_strength']})")

        sampler_name = str(request.sampler or comps["sampler"]).strip()
        wf.update({
            "concat_pass1": {
                "inputs": {"video_latent": pass1_video, "audio_latent": ["empty_audio", 0]},
                "class_type": "LTXVConcatAVLatent"
            },
            "guider_pass1": {
                "inputs": {"model": guider_model, "positive": active_positive, "negative": active_negative, "cfg": cfg},
                "class_type": "CFGGuider"
            },
            "noise_pass1": {"inputs": {"noise_seed": seed}, "class_type": "RandomNoise"},
            "sampler_select_pass1": {"inputs": {"sampler_name": sampler_name}, "class_type": "KSamplerSelect"},
            "scheduler_pass1": {
                "inputs": {
                    "steps": steps,
                    "max_shift": float(comps["max_shift"]),
                    "base_shift": float(comps["base_shift"]),
                    "stretch": True,
                    "terminal": float(comps["terminal"]),
                    "latent": ["concat_pass1", 0]
                },
                "class_type": "LTXVScheduler"
            },
            "sampler_pass1": {
                "inputs": {
                    "noise": ["noise_pass1", 0], "guider": ["guider_pass1", 0], "sampler": ["sampler_select_pass1", 0],
                    "sigmas": ["scheduler_pass1", 0], "latent_image": ["concat_pass1", 0]
                },
                "class_type": "SamplerCustomAdvanced"
            },
            "separate_pass1": {"inputs": {"av_latent": ["sampler_pass1", 0]}, "class_type": "LTXVSeparateAVLatent"},
            "crop_guides": {
                "inputs": {"positive": active_positive, "negative": active_negative, "latent": ["separate_pass1", 0]},
                "class_type": "LTXVCropGuides"
            },
        })

        # Pass 2 (refinement) nodes; skipped in single-pass mode
        two_pass_nodes = {
            "latent_upsampler": {
                "inputs": {"samples": ["crop_guides", 2], "upscale_model": ["upscaler_loader", 0], "vae": ["vae_loader", 0]},
                "class_type": "LTXVLatentUpsampler"
            },
            "start_inplace_2": {
                "inputs": {
                    "strength": float(comps["guide_strength"]),
                    "bypass": False,
                    "vae": ["vae_loader", 0],
                    "image": ["start_long_edge", 0],
                    "latent": ["latent_upsampler", 0]
                },
                "class_type": "LTXVImgToVideoInplace"
            },
            "concat_pass2": {
                "inputs": {"video_latent": ["start_inplace_2", 0], "audio_latent": ["separate_pass1", 1]},
                "class_type": "LTXVConcatAVLatent"
            },
            "guider_pass2": {
                "inputs": {
                    "model": guider_model, "positive": ["crop_guides", 0], "negative": ["crop_guides", 1],
                    "cfg": float(comps["refine_cfg"])
                },
                "class_type": "CFGGuider"
            },
            "noise_pass2": {"inputs": {"noise_seed": refine_seed}, "class_type": "RandomNoise"},
            "sampler_select_pass2": {"inputs": {"sampler_name": str(comps["refine_sampler"])}, "class_type": "KSamplerSelect"},
            "sigmas_pass2": {"inputs": {"sigmas": str(comps["refine_sigmas"])}, "class_type": "ManualSigmas"},
            "sampler_pass2": {
                "inputs": {
                    "noise": ["noise_pass2", 0], "guider": ["guider_pass2", 0], "sampler": ["sampler_select_pass2", 0],
                    "sigmas": ["sigmas_pass2", 0], "latent_image": ["concat_pass2", 0]
                },
                "class_type": "SamplerCustomAdvanced"
            },
            "separate_pass2": {"inputs": {"av_latent": ["sampler_pass2", 0]}, "class_type": "LTXVSeparateAVLatent"},
            "vae_decode": {
                "inputs": {"samples": ["separate_pass2", 0], "vae": ["vae_loader", 0]},
                "class_type": "VAEDecode"
            }
        }
        if single_pass:
            # The crop_guides output is the final video latent; align its colours with the pinned prefix, then decode
            final_latent = ["crop_guides", 2]
            if has_prefix_latent:
                wf["ltx_adain_latent"] = {
                    "inputs": {"latents": final_latent, "reference": ["load_prefix_latent", 0], "factor": 1.0},
                    "class_type": "LTXVAdainLatent"
                }
                final_latent = ["ltx_adain_latent", 0]
            wf["vae_decode"] = {"inputs": {"samples": final_latent, "vae": ["vae_loader", 0]}, "class_type": "VAEDecode"}
        else:
            wf.update(two_pass_nodes)
            final_latent = ["separate_pass2", 0]

        slice_batch_idx = int(request.prefix_frames) if request.prefix_frames > 0 else 0
        if request.core_frames is not None and request.core_frames < num_frames:
            wf["slice_core"] = {
                "inputs": {
                    "image": ["vae_decode", 0],
                    "batch_index": int(slice_batch_idx),
                    "length": int(request.core_frames)
                },
                "class_type": "ImageFromBatch"
            }
            video_images_input = ["slice_core", 0]
            log(f"Configured ComfyUI ImageFromBatch to output {request.core_frames} core frames directly into MP4 (LTX)")
        else:
            video_images_input = ["vae_decode", 0]

        # Post-core processing: VFI frame interpolation and/or spatial upscale
        fps_mult = max(1, int(request.fps_multiplier or self.settings.get("fps_multiplier", 1)))
        size_mult = float(request.size_multiplier if request.size_multiplier is not None else self.settings.get("size_multiplier", 1.0))
        final_fps = int(round(fps * fps_mult))

        if fps_mult > 1:
            wf["vfi_core"] = {
                "inputs": {
                    "ckpt_name": "rife47.pth",
                    "frames": video_images_input,
                    "clear_cache_after_n_frames": 10,
                    "multiplier": fps_mult,
                    "fast_mode": True,
                    "ensemble": True,
                    "scale_factor": 1.0,
                    "dtype": "float32",
                    "torch_compile": False,
                    "batch_size": 1
                },
                "class_type": "RIFE VFI"
            }
            video_images_input = ["vfi_core", 0]
            log(f"Configured RIFE VFI frame interpolation (LTX): multiplier={fps_mult} ({fps}fps -> {final_fps}fps)")

        if size_mult > 1.0:
            target_w, target_h = self.snap_dimensions(int(round(width * size_mult)), int(round(height * size_mult)))
            wf["scale_core"] = {
                "inputs": {
                    "image": video_images_input,
                    "upscale_method": "lanczos",
                    "width": target_w,
                    "height": target_h,
                    "crop": "disabled"
                },
                "class_type": "ImageScale"
            }
            video_images_input = ["scale_core", 0]
            log(f"Configured ImageScale (lanczos, LTX): {width}x{height} -> {target_w}x{target_h} (scale={size_mult})")

        wf.update({
            "create_video": {
                "inputs": {
                    "images": video_images_input,
                    "fps": final_fps
                },
                "class_type": "CreateVideo"
            },
            "save_video": {
                "inputs": {
                    "video": ["create_video", 0],
                    "filename_prefix": prefix_str,
                    "format": "mp4",
                    "codec": "h264"
                },
                "class_type": "SaveVideo"
            }
        })

        save_tail_latent = bool(single_pass and request.save_tail and request.tail_frames > 0)
        if save_tail_latent:
            wf["cut_tail_latent"] = {
                "inputs": {"samples": final_latent, "dim": "t", "index": -int(request.tail_frames), "amount": int(request.tail_frames)},
                "class_type": "LatentCut"
            }
            wf["save_tail_latent"] = {
                "inputs": {"samples": ["cut_tail_latent", 0], "filename_prefix": f"{prefix_str}-tail"},
                "class_type": "SaveLatent"
            }
            log(f"Configured native LatentCut (dim=t, amount={request.tail_frames}) + SaveLatent for LTX: prefix={prefix_str}-tail")

        if request.save_tail_image:
            wf["slice_tail_image"] = {
                "inputs": {
                    "image": ["vae_decode", 0],
                    "batch_index": int(num_frames - 1),
                    "length": 1
                },
                "class_type": "ImageFromBatch"
            }
            wf["save_tail_image"] = {
                "inputs": {
                    "images": ["slice_tail_image", 0],
                    "filename_prefix": f"{prefix_str}-tail"
                },
                "class_type": "SaveImage"
            }
            log(f"Configured ComfyUI ImageFromBatch (last frame {num_frames - 1}) + SaveImage for LTX: prefix={prefix_str}-tail")

        return self._execute_comfy_workflow(
            wf=wf,
            prefix_str=prefix_str,
            out_video_name=out_video_name,
            save_tail_latent=save_tail_latent,
            save_tail_image=request.save_tail_image,
            progress_callback=request.progress_callback
        )
class HunyuanVideoGenerator(BaseVideoGenerator):
    """
    HunyuanVideo 1.5 Video Generator via ComfyUI.
    Uses HunyuanVideo15ImageToVideo conditioning, SigLIP vision encoding,
    DualCLIPLoader (Qwen-2.5-VL-7B + ByT5 small glyphs), 3D Causal VAE,
    ModelSamplingSD3 shift=7.0, and KSampler.
    Supports native 5D latent video block chaining and tail frame slicing.
    """

    service = "comfyui"
    engine_id = "hunyuan"
    family = "hunyuan"
    temporal_stride = 4
    spatial_stride = 16
    default_fps = 24
    max_frames = 129
    native_horizon_frames = 81
    supports_latent_prefix = True  # in-canvas latent prefix (HunyuanLatentPrefixToVideo node) + AdaIN

    @classmethod
    def resolve_components(
        cls,
        model_name: str,
        header: Optional[Dict[str, Any]] = None,
        settings: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        comps = {
            "text_encoder": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "text_encoder_2": "byt5_small_glyphxl_fp16.safetensors",
            "vae": "hunyuanvideo15_vae_fp16.safetensors",
            "clip_vision": "sigclip_vision_patch14_384.safetensors",
            "shift": 7.0,
            "steps": 30,
            "cfg": 6.0,
            "sampler": "euler",
            "scheduler": "normal",
        }
        if settings:
            for k in ("text_encoder", "text_encoder_2", "vae", "clip_vision", "shift", "steps", "cfg", "sampler", "scheduler"):
                if k in settings and settings[k] is not None:
                    comps[k] = settings[k]
        return comps

    @classmethod
    def matches_model(cls, header: Dict[str, Any], filename: str = "") -> bool:
        fn_lower = Path(filename).name.lower() if filename else ""
        meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        arch_meta = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()

        if "hunyuan" in fn_lower or "hunyuan" in arch_meta:
            return True

        tensor_keys = [k for k in header.keys() if k != "__metadata__"] if isinstance(header, dict) else []
        if tensor_keys:
            if any("hunyuan" in k for k in tensor_keys):
                return True
            for k in ("img_in.proj.weight", "model.diffusion_model.img_in.proj.weight"):
                t_info = header.get(k)
                if isinstance(t_info, dict) and isinstance(t_info.get("shape"), list):
                    if len(t_info["shape"]) == 5 and t_info["shape"][1] in (65, 33, 32, 16):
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

        if "hunyuan" in base_ver or "hunyuan" in fn_lower:
            return True

        if header and isinstance(header, dict):
            tensor_keys = [k for k in header.keys() if k != "__metadata__"]
            sample = " ".join(tensor_keys[:120]).lower()
            if "hunyuan" in sample:
                return True
        return False

    def generate(self, request: VideoRequest) -> GenerationResult:
        unet_name = str(request.model or self.settings.get("model") or "").strip()
        if not unet_name:
            unet_name = "hunyuanvideo1.5_720p_i2v_fp16.safetensors"

        # Cheap argument checks first: a bad request must not touch the disk (the model header read can be slow on a share)
        has_prefix_latent = bool(request.prefix_latent_path and Path(str(request.prefix_latent_path)).is_file())
        if request.prefix_latent_path and not has_prefix_latent:
            return GenerationResult(success=False, error=f"Prefix latent file not found: {request.prefix_latent_path}")
        image_path = request.image_path
        if not has_prefix_latent and (not image_path or not Path(image_path).is_file()):
            return GenerationResult(success=False, error=f"Anchor image is required for HunyuanVideo I2V generation (got: {image_path})")

        full_path = discovery._locate_comfy_file(unet_name, ("diffusion_models", "unet"))
        header = lora_inspector.read_safetensors_header(full_path) if full_path else None
        comps = self.resolve_components(model_name=unet_name, header=header, settings=self.settings)

        text_enc1 = comps.get("text_encoder", "qwen_2.5_vl_7b_fp8_scaled.safetensors")
        text_enc2 = comps.get("text_encoder_2", "byt5_small_glyphxl_fp16.safetensors")
        vae_name = comps.get("vae", "hunyuanvideo15_vae_fp16.safetensors")
        clip_vision_name = comps.get("clip_vision", "sigclip_vision_patch14_384.safetensors")
        shift = float(self.settings.get("shift") or comps.get("shift", 7.0))
        default_steps = comps.get("steps", 30)
        default_cfg = comps.get("cfg", 6.0)
        default_sampler = comps.get("sampler", "euler")
        default_scheduler = comps.get("scheduler", "normal")

        # Temporal stride snapping: length = 4 * k + 1
        raw_frames = int(request.num_frames or self.settings.get("num_frames") or 81)
        k_blocks = max(4, round((raw_frames - 1) / self.temporal_stride))
        num_frames = min(self.max_frames, k_blocks * self.temporal_stride + 1)

        width = snap_to_step(request.width or self.settings.get("width", 848), step=self.spatial_stride, default=848)
        height = snap_to_step(request.height or self.settings.get("height", 480), step=self.spatial_stride, default=480)
        seed = random.randint(1, 10**14) if request.seed in (-1, None) else int(request.seed)
        steps = int(request.steps or self.settings.get("steps") or default_steps)
        cfg = float(request.cfg if request.cfg is not None else (self.settings.get("cfg") or default_cfg))
        sampler_name = str(request.sampler or self.settings.get("sampler") or default_sampler).strip().lower()
        scheduler = str(self.settings.get("scheduler") or default_scheduler).strip().lower()

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        req_hash = uuid.uuid4().hex[:6]
        prefix_str = request.run_prefix or f"{timestamp}-{req_hash}"
        out_video_name = request.out_video_name or f"{prefix_str}-hunyuan.mp4"

        # Anchor image for I2V (a latent prefix replaces it as the start state of the block); presence was checked above
        uploaded_image_name = None
        prefix_latent_name = None
        if not has_prefix_latent:
            try:
                uploaded_image_name = comfy_client.upload_file_to_comfy(
                    image_path,
                    run_prefix=prefix_str,
                    suffix="anchor"
                )
            except Exception as ex:
                return GenerationResult(success=False, error=f"Failed to upload anchor image {image_path} to ComfyUI: {ex}")
        else:
            try:
                prefix_latent_name = comfy_client.upload_file_to_comfy(
                    request.prefix_latent_path, custom_filename=Path(request.prefix_latent_path).name,
                    run_prefix=prefix_str, suffix="prefix"
                )
            except Exception as ex:
                return GenerationResult(success=False, error=f"Failed to upload prefix latent {request.prefix_latent_path} to ComfyUI: {ex}")

        # Multipliers
        fps_mult = max(1, int(request.fps_multiplier or 1))
        size_mult = float(request.size_multiplier or 1.0)
        base_fps = int(request.fps or self.default_fps)
        final_fps = base_fps * fps_mult

        wf: Dict[str, Any] = {
            "unet_loader": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": unet_name,
                    "weight_dtype": request.weight_dtype or "default"
                }
            },
            "clip_loader": {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": text_enc1,
                    "clip_name2": text_enc2,
                    "type": "hunyuan_video_15"
                }
            },
            "vae_loader": {
                "class_type": "VAELoader",
                "inputs": {
                    "vae_name": vae_name
                }
            },
            "positive": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "clip": ["clip_loader", 0],
                    "text": request.prompt.strip()
                }
            },
            "negative": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "clip": ["clip_loader", 0],
                    "text": (request.negative_prompt or "").strip()
                }
            },
            "hunyuan_i2v": {
                "class_type": "HunyuanVideo15ImageToVideo",
                "inputs": {
                    "positive": ["positive", 0],
                    "negative": ["negative", 0],
                    "vae": ["vae_loader", 0],
                    "width": width,
                    "height": height,
                    "length": num_frames,
                    "batch_size": 1
                }
            }
        }
        if has_prefix_latent:
            # The block starts from the previous block's tail latent pinned in the canvas (no VAE re-encode)
            log(f"Configuring IN-CANVAS LATENT PREFIX for Hunyuan (HunyuanLatentPrefixToVideo + WanLatentPrefixLock/Restore): {prefix_latent_name}")
            wf["load_prefix_latent"] = {"class_type": "LoadLatent", "inputs": {"latent": prefix_latent_name}}
        else:
            wf.update({
                "clip_vision_loader": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": clip_vision_name}},
                "load_image": {"class_type": "LoadImage", "inputs": {"image": uploaded_image_name}},
                "clip_vision_encode": {
                    "class_type": "CLIPVisionEncode",
                    "inputs": {"clip_vision": ["clip_vision_loader", 0], "image": ["load_image", 0], "crop": "center"}
                },
            })
            wf["hunyuan_i2v"]["inputs"]["start_image"] = ["load_image", 0]
            wf["hunyuan_i2v"]["inputs"]["clip_vision_output"] = ["clip_vision_encode", 0]

        # Dynamic LoRA chaining on UNET
        cur_model = ["unet_loader", 0]
        if request.loras:
            lora_idx = 1
            for lora_entry in request.loras:
                l_name = str(lora_entry.get("name") or "").strip()
                l_strength = get_lora_strength(lora_entry, 1.0)
                if l_name and l_name.lower() not in ("none", "disabled", "false", ""):
                    lora_fn = normalize_lora_name(l_name)
                    node_key = f"lora_{lora_idx}"
                    wf[node_key] = {
                        "class_type": "LoraLoaderModelOnly",
                        "inputs": {
                            "model": cur_model,
                            "lora_name": lora_fn,
                            "strength_model": l_strength
                        }
                    }
                    cur_model = [node_key, 0]
                    lora_idx += 1

        # Model sampling shift
        wf["model_sampling"] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": cur_model,
                "shift": shift
            }
        }

        sampler_model = ["model_sampling", 0]
        canvas_latent = ["hunyuan_i2v", 2]
        cond_node = "hunyuan_i2v"
        if has_prefix_latent:
            # Conditioning concat image/mask are built from the prefix latent itself and the prefix is pinned in the canvas
            wf["hunyuan_latent_prefix"] = {
                "class_type": "HunyuanLatentPrefixToVideo",
                "inputs": {
                    "positive": ["hunyuan_i2v", 0], "negative": ["hunyuan_i2v", 1], "latent": canvas_latent,
                    "prefix_latent": ["load_prefix_latent", 0],
                    # strength 0: no noise_mask pinning. HunyuanVideo has no per-frame timesteps, clean pinned frames at
                    # high sigma push the rest of the block into pure noise; the prefix conditions through concat only
                    "strength": 0.0
                }
            }
            canvas_latent = ["hunyuan_latent_prefix", 2]
            cond_node = "hunyuan_latent_prefix"
            # Same sampler hooks as Wan (model independent): x0 prediction of the prefix frames is clamped to the pristine
            # prefix latent, CFG is lowered on the prefix and ramped up after it (no text-guidance shock at the seam)
            ramp_l = int(getattr(request, "ramp_latents", 3) if getattr(request, "ramp_latents", None) is not None else 3)
            min_c = float(getattr(request, "min_cfg", 1.0) if getattr(request, "min_cfg", None) is not None else 1.0)
            wf["hunyuan_prefix_lock"] = {
                "class_type": "WanLatentPrefixLock",
                "inputs": {"model": sampler_model, "prefix_latent": ["load_prefix_latent", 0], "ramp_latents": ramp_l, "min_cfg": min_c}
            }
            sampler_model = ["hunyuan_prefix_lock", 0]

        wf["sampler"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": sampler_model,
                "positive": [cond_node, 0],
                "negative": [cond_node, 1],
                "latent_image": canvas_latent,
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": 1.0
            }
        }

        final_latent = ["sampler", 0]
        if has_prefix_latent:
            # Pristine prefix back in place + AdaIN of the new frames to the prefix statistics (no colour drift)
            wf["hunyuan_prefix_restore"] = {
                "class_type": "WanLatentPrefixRestore",
                "inputs": {"samples": final_latent, "prefix_latent": ["load_prefix_latent", 0]}
            }
            final_latent = ["hunyuan_prefix_restore", 0]

        wf["vae_decode"] = {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": final_latent,
                "vae": ["vae_loader", 0]
            }
        }

        video_images_input = ["vae_decode", 0]
        # 1-frame I2V chaining: the first decoded frame repeats the previous block's last frame, drop it
        slice_start = int(request.prefix_frames) if request.prefix_frames > 0 else 0
        if request.core_frames is not None and request.core_frames < num_frames:
            wf["slice_core"] = {
                "class_type": "ImageFromBatch",
                "inputs": {
                    "image": ["vae_decode", 0],
                    "batch_index": slice_start,
                    "length": int(request.core_frames)
                }
            }
            video_images_input = ["slice_core", 0]
            log(f"Configured ComfyUI ImageFromBatch core (Hunyuan): start={slice_start}, length={request.core_frames}")
        if fps_mult > 1:
            wf["vfi_core"] = {
                "inputs": {
                    "ckpt_name": "rife47.pth",
                    "frames": video_images_input,
                    "clear_cache_after_n_frames": 10,
                    "multiplier": fps_mult,
                    "fast_mode": True,
                    "ensemble": True,
                    "scale_factor": 1.0,
                    "dtype": "float32",
                    "torch_compile": False,
                    "batch_size": 1
                },
                "class_type": "RIFE VFI"
            }
            video_images_input = ["vfi_core", 0]
            log(f"Configured RIFE VFI frame interpolation (Hunyuan): multiplier={fps_mult} ({base_fps}fps -> {final_fps}fps)")

        if size_mult != 1.0:
            target_w = snap_to_step(int(width * size_mult), step=self.spatial_stride, default=width)
            target_h = snap_to_step(int(height * size_mult), step=self.spatial_stride, default=height)
            wf["scale_core"] = {
                "inputs": {
                    "image": video_images_input,
                    "upscale_method": "lanczos",
                    "width": target_w,
                    "height": target_h,
                    "crop": "disabled"
                },
                "class_type": "ImageScale"
            }
            video_images_input = ["scale_core", 0]

        wf["create_video"] = {
            "class_type": "CreateVideo",
            "inputs": {
                "images": video_images_input,
                "fps": final_fps
            }
        }
        wf["save_video"] = {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["create_video", 0],
                "filename_prefix": prefix_str,
                "format": "mp4",
                "codec": "h264"
            }
        }

        # Tail latent slicing (LatentCut)
        if request.save_tail and request.tail_frames > 0:
            wf["cut_tail_latent"] = {
                "class_type": "LatentCut",
                "inputs": {
                    "samples": final_latent,
                    "dim": "t",
                    "index": -int(request.tail_frames),
                    "amount": int(request.tail_frames)
                }
            }
            wf["save_tail_latent"] = {
                "class_type": "SaveLatent",
                "inputs": {
                    "samples": ["cut_tail_latent", 0],
                    "filename_prefix": f"{prefix_str}-tail"
                }
            }

        # Tail image slicing
        if request.save_tail_image:
            wf["slice_tail_image"] = {
                "class_type": "ImageFromBatch",
                "inputs": {
                    "image": ["vae_decode", 0],
                    "batch_index": int(num_frames - 1),
                    "length": 1
                }
            }
            wf["save_tail_image"] = {
                "class_type": "SaveImage",
                "inputs": {
                    "images": ["slice_tail_image", 0],
                    "filename_prefix": f"{prefix_str}-tail"
                }
            }

        return self._execute_comfy_workflow(
            wf=wf,
            prefix_str=prefix_str,
            out_video_name=out_video_name,
            save_tail_latent=(request.save_tail and request.tail_frames > 0),
            save_tail_image=request.save_tail_image,
            progress_callback=request.progress_callback
        )
