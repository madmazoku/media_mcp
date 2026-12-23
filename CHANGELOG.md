# Changelog

All notable changes to the `media_mcp` project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Each release version `0.<N>.0` directly corresponds to task **AI-<N>**.

## [0.24.0] - 2026-12-23 (AI-24)

Outpaint (`fit: "outpaint"`) hides the seam between the original and the new area on every engine.

### Changed
- Default `denoise` for outpaint is 0.75 instead of 0.85: with mirrored context 0.85 repaints the strip into a different lighting, while 0.65 and lower lets the mirrored copy show through (checked on flux1 and sdxl).
- FLUX.1, FLUX.2, Krea 2 and SDXL (ComfyUI) inpaint/outpaint wrap the model in ComfyUI `DifferentialDiffusion`, so the soft mask edge acts as a gradual denoise strength and the repainted area blends into the original instead of ending in a visible vertical edge.
- SDXL on A1111 inpaint/outpaint turns on A1111's built-in "Soft Inpainting" script (`extensions-builtin/soft-inpainting`), the A1111 counterpart of Differential Diffusion. Engine settings `soft_inpainting` (default `true`) and `soft_inpainting_params` (default A1111's `[1, 0.5, 4, 0, 0.5, 2]`: schedule bias, preservation strength, transition contrast boost, mask influence, difference threshold, difference contrast) control it. Same source, seed and prompt: the brightness dip at the right seam shrank from about 20 to about 15 levels; no regressions seen.
- The new area is filled by tiling the original with mirrored neighbours (horizontal, vertical and diagonal flips) instead of stretching the edge row/column, so lines and colours continue across the border for any padding width. The area is only context: the mask still repaints it.
- The repaint mask reaches back into the original on every extended side with a linear ramp (255 -> 0) instead of a hard 4 px edge; sides that were not extended are untouched. New config key `outpaint_blend_percent` (default 6, max 25, `0` restores the strict edge) sets the ramp width as a share of the original's shorter side.

## [0.23.0] - 2026-12-23 (AI-23)

LoRA compatibility checking against the concrete target model and Pony vs Illustrious separation.

### Added
- Added `src/core/lora_compat.py` to check LoRA layer shapes against the concrete model checkpoint header in `media_get_loras`.
- `media_get_loras` now separates **Pony** and **Illustrious** LoRAs using content-first detection (trained-on model metadata, tags, and file names last).
- Added `tests/test_24_lora_compat.py` covering layer-shape compatibility checks and Pony/Illustrious separation.

## [0.22.0] - 2026-12-23 (AI-22)

File upload into the server, so a remote client without a shared disk can use its own images and masks.

### Added
- `PUT /upload/<name>` on the SSE server (Bearer token, `Content-Type: application/octet-stream`, size cap `media_mcp_max_upload_mb`, default 512): stores a raw image in the server's `temp/uploads` after checking that it opens as PNG/JPEG/WEBP, and returns `{"path": ...}`, which any `*_path` argument accepts. Rejected uploads are drained so the client reads the status code (this also fixes connection resets on early 401/403 replies).
- Automatic cleanup of the whole temp folder: files older than `temp_retention_hours` (default 24, `0` disables) are deleted together with the folders they leave empty (the folder itself and young folders stay). It runs at server start, on uploads and on tool calls, at most every 30 minutes.

## [0.21.0] - 2026-12-23 (AI-21)

Review fixes, part 2: de-duplication of the video and image generators, plus a checkpoint name fix. No tool or schema changes.

### Refactored
- Wan, LTX and Hunyuan share one `_append_video_output` (RIFE VFI, rescale, CreateVideo, SaveVideo) instead of three copies; graphs are unchanged (snapshot tests added).
- `image_engine.generate_image` split into small helpers (size/fit validation, run naming, mask loading, source normalisation, spec writing); behaviour and error messages are unchanged.
- Flux1, Flux2, SDXL-Comfy and Krea 2 generators share `BaseImageGenerator` helpers (`_chain_loras`, `_upload_input`, `_submit_and_save`, `_result_metadata`) instead of four copies of the LoRA chain, upload, queue/download/save and metadata code. Queue/execution/missing-image errors now use one wording across these engines.
- Checkpoint name fallback no longer takes any "1.5" in a file name for SD 1.5 (`ace_step_1.5...` was reported as `sd15`); real SD 1.5 name patterns still match. Verified against every model header under `ComfyUI/models`: structure alone classifies all of them as before.

## [0.20.0] - 2026-12-22 (AI-20)

Review fixes (code review of the whole project). Nothing in this release was executed by the author; run the full test suite before merging.

### Security
- SSE server binds to `127.0.0.1` by default (new config keys `media_mcp_host`, `media_mcp_token`, `media_mcp_allowed_origins`; `--host=` flag). Optional bearer token, `Origin` allow-list (DNS-rebinding guard), `Content-Type: application/json` enforced (415), 10 MiB body cap, media file serving limited to the artifact directories and an extension allow-list.

### Changed
- Wan `shift`, the wan-fast distillation LoRA names/strength and the LTX model-file aliases (`unet_fp8`, `unet_bf16`, `unet_sulphur_fp8`, `unet_sulphur_bf16`) moved from inline literals into `resolve_components()`. Defaults are identical; each can be overridden through the video settings.

### Fixed
- `POST /messages?session_id=<unknown>` answers 404 `Session not found` instead of silently handling the request statelessly.
- `media_interrupt` reports `interrupted: false` (and says so) when nothing was running, instead of always claiming success.
- `media_reload_modules` waits for the GPU lock (5 s) and refuses while a generation is running, instead of swapping module objects under a running generator.
- LTX settings: the pre-0.20 key `text_encoder_proj` is honoured again (the new name `text_encoder_projection` wins when both are set).
- `video_generate` tool description no longer claims that LTX/Hunyuan cannot chain through latents.
- Custom ComfyUI nodes: the prefix-fitting code shared by `LTXLatentPrefixToVideo` and `HunyuanLatentPrefixToVideo` lives in `prefix_utils.py` (ComfyUI restart required to load it).
- Test hygiene: an image-engine test no longer writes a `*-spec.json` into the working directory.
- LTX prefix-lock ramp no longer collapses to a constant (`torch.linspace(...)[1:-1]`).
- Hunyuan: `ImageScale` input name, RIFE interpolation node restored, null-safe LoRA parameters.
- ffmpeg engine: no stdin hangs, timeouts, stderr tail in errors, `get_duration`/`extract_poster` raise instead of returning silent defaults, unique concat list with quote escaping and cleanup; poster failure is non-fatal.
- ComfyUI client: abandoned prompts are cancelled (targeted `/interrupt` + queue delete), empty-body responses tolerated, disk fallback only when ComfyUI is unresponsive and the file is stable, missing tail latent is refused.
- Interrupt flag no longer leaks into the next job; `JobManager` refuses to overwrite queued/running jobs and cancels running jobs race-free.
- HTTP `Range` parsing follows RFC 9110 (suffix ranges), `HEAD` support, per-session response routing, stdout newline normalisation.
- LoRA names keep subfolders and dots (`media_get_loras` name == `loras[].name`); Wan pair derivation preserves case; missing Wan bundle raises a clear error; safetensors header cache keyed by (path, mtime, size) with working `clear_cache()`.
- Native resolution keeps the requested aspect ratio (joint clamp + best grid neighbour); JSON `null` options fall back to defaults; backend errors become structured results; passive crop saved into the images directory; paths serialised as POSIX.
- FLUX.1 / FLUX.2 / Klein / Krea 2 LoRA classification by tensor structure first; name heuristics are token-bounded (`xlabs`, `swan`, `_f16`, `database`).
- `scenario.json` no longer forbids `loras` for `flux2`; example `mcp_image_generate_img2img.json` has the required `model`.
- `tests/test_mcp_and_cli.py` was missing `import requests`.
- LTX overlap seam: `LTXLatentPrefixToVideo` no longer ramps the noise mask after the prefix (it dragged the first new latents toward the empty, gray canvas); `ramp_latents` is a Wan-only CFG ramp. Requires copying/reloading the custom node into ComfyUI.
- FLUX.2 txt2img uses `EmptyFlux2LatentImage` (128-channel, 1/16 grid) instead of the SD3 latent node, as the official templates do.

- Video timing validator uses the runtime's latent quantization (`core_latent_count` / `tail_latent_count` / `block_frame_budget`), counts the real chain prefix and allows exactly `max_frames`.
- Hunyuan no longer silently ignores `overlap`: it cannot chain through latents (`supports_latent_prefix = False`), so blocks chain through the tail image; the repeated first frame is sliced off before RIFE/scale.
- `video_generate` requests accept partial `image` / `video` overlays on top of `scenario_path` (`image_root_overlay` / `video_root_overlay`); the merged scenario is still validated in full.
- FLUX.2 Klein **base** checkpoints (`base` token in the file name) use the official template settings: `CFGGuider` (cfg 5, empty negative prompt) and 20 `Flux2Scheduler` steps; distilled workflows are unchanged. Values come from the Comfy-Org templates and have not been run against a live ComfyUI.

- **LTX 2.3 rebuilt on the proven two-pass recipe** (same as the `audio_to_video` project): pass 1 at half resolution (`EmptyLTXVLatentVideo` + `LTXVEmptyLatentAudio` joined by `LTXVConcatAVLatent`, `LTXVImgToVideoInplace` 0.9 on the `LTXVPreprocess`-ed start image, distilled LoRA 0.7, cfg 1, 25 steps, `euler_ancestral`), `LTXVLatentUpsampler` x2, start image re-applied, pass 2 with `ManualSigmas` + `gradient_estimation`, then `VAEDecode`. The old single-pass workflow (cfg 3, LoRA 0.2, `LTXVAddGuide` start) produced hatching artifacts and a static background. All recipe values are defaults in `LtxVideoGenerator.resolve_components()` and can be overridden through settings. Final size is a multiple of 64 (832x480 becomes 832x448). Tested on a live server with `ltx-2.3-22b-dev-fp8`, `ltx-2.3-22b-dev`, `sulphur_dev_bf16_model` and `sulphur_dev_model_fp8mixed`.
- Hunyuan latent chaining (`overlap > 0`): the previous block's tail latent is pinned in the canvas by the new `HunyuanLatentPrefixToVideo` custom node, which also builds the I2V `concat_latent_image`/`concat_mask` conditioning from the prefix latent (no start image, no VAE re-encode; needs a ComfyUI restart to register the node), colours aligned with `LTXVAdainLatent`, the tail latent is cut after the alignment. On master Hunyuan only saved tail latents and never consumed them. The prefix conditions through `concat` plus the Wan sampler hooks (`WanLatentPrefixLock` x0 clamp and CFG ramp, `WanLatentPrefixRestore` colour lock; `ramp_latents`/`min_cfg` apply) (no `noise_mask` pinning: HunyuanVideo has no per-frame timesteps and pinned clean frames turned the whole block into noise). Live result is experimental: colours match (AdaIN) but the first frames after the seam lose detail and pose continuity; the model was trained on a single start frame. Use a small overlap (about 0.1 s) or `overlap: 0` (tail-image chaining) for the best seams.
- LTX workflow per block (`.video.passes`, unset = auto): a block that takes or saves a tail latent (`overlap > 0`) runs one full-resolution pass with the recipe's pass-1 values, because the latent chain needs full-size latents: the previous tail latent is pinned in the canvas by `LTXLatentPrefixToVideo` (no VAE re-encode), colours are aligned with `LTXVAdainLatent`, the tail latent is saved via `LatentCut` + `SaveLatent`. Every other block runs the two-pass recipe above and chains through the tail image (`overlap: 0`). `passes: 1` forces the single pass, `passes: 2` forces two passes (then `overlap > 0` is ignored with a warning and a prefix latent is refused). Chaining capability is decided per settings (`BaseVideoGenerator.chains_through_latents(settings)`) in the timing validator and the runtime. Both chaining modes exist for every engine; latent chaining is good on Wan and LTX, weak on Hunyuan (see below).
- LTX model classification: a bare `scale_shift_table` key no longer marks a model as `ltx` (ACE-Step audio checkpoints were listed as LTX); structure markers are `adaln_single`, `patchify_proj` or `transformer_blocks.0.attn1` with `caption_projection`.
- Scenario `fps` defaults to the engine's native rate (16 Wan, 24 LTX/Hunyuan) instead of a fixed 16; the schema no longer declares a misleading default.
- Classification is structure-first: a readable header that matches no strategy is reported as `unknown` (not guessed as SDXL); LoRA tensor evidence (SDXL `lora_te*`, FLUX.1/2 hidden size, Krea 2 layouts) decides before metadata and file names for SDXL, SDXL-Comfy and FLUX.1.
- A1111 checkpoint switching compares names exactly (hash suffix, extension, case and path separators normalised) instead of by substring, so `pony` no longer matches `ponyRealism_v2`.
- MCP: `ping` is answered, `initialize` reports the real package version (was a hardcoded `2.0.0`).
- The unenforced `max_video_duration` setting is gone from the code and docs (the schema keeps it as a deprecated, ignored key so existing configs stay valid).
- SSE server stays quiet when a client drops the connection (`BrokenPipe` / `ConnectionReset` / `ConnectionAborted`) instead of printing a traceback.

### Changed
- GPU serialization is cross-process: `GpuLock` (thread lock + advisory file lock `.gpu.lock` in the workflows directory); `media_get_status` reports BUSY when another process holds the GPU.
- Tool descriptions and docs (README, ARCHITECTURE, MODELS_AND_ENGINES) now cover `sdxl-comfy`, `krea2`, `hunyuan`, FLUX tensor ground truth, SSE security and the LoRA naming contract.

### Removed
- Orphan `schemas/image_spec.json`.
- Dead helpers: `comfy_client.copy_to_comfy_input`, `tools.TOOL_REGISTRY` and `lora_inspector.read_safetensors_metadata`.

### Tests
- New: `test_11_ffmpeg_engine`, `test_12_comfy_client`, `test_13_interrupt_and_jobs`, `test_14_sse_server`, `test_15_discovery_names`, `test_16_image_engine_robustness`, `test_17_lora_classification`, `test_18_schema_engine_parity`, `test_19_video_timing`, `test_20_gpu_lock`, `test_21_flux2_klein_base`, `test_22_a1111_checkpoint_match`.

### Known gaps (not addressed)
`GpuLock` only guards processes sharing the same output directory; Klein 9B base VAE (the official 9B template names `full_encoder_small_decoder.safetensors`) is left at `flux2-vae.safetensors`.

## [0.19.0] - 2026-12-22 (AI-19)

### Added
- **Krea 2 Image Generator (`krea2`)**:
  - Implemented `Krea2ImageGenerator(BaseImageGenerator)` communicating with ComfyUI (`spatial_stride=16`, `default_cfg=1.0`, `default_guidance=None`, `default_steps=8`, `default_sampler="euler"`, `default_scheduler="simple"`, `allow_unclassified_loras=False`).
  - Added profile resolution for **Turbo** (`8` steps, `cfg=1.0`) and **Raw** (`50` steps, `cfg=3.5`) using `CLIPLoader` (`type="krea2"`, `qwen3vl_4b_fp8_scaled.safetensors`), `VAELoader` (`qwen_image_vae.safetensors`), `UNETLoader`, `ModelSamplingFlux` (`base_shift=0.5`, `max_shift=1.15`), and `KSampler`.
  - Supports `txt2img`, `img2img`, and `inpaint`/`outpaint` workflows, dynamic `LoraLoaderModelOnly` chaining, and `ConditioningZeroOut` (when `cfg <= 1.0` without negative prompt) vs `CLIPTextEncode`.
  - Added safetensors model and LoRA classification in `Krea2ImageGenerator.matches_model()` / `matches_lora()` with strict isolation from `flux1-krea-dev`, `flux2`, and `sdxl-comfy`.
  - Registered `krea2` in `IMAGE_GENERATOR_REGISTRY`, `get_model_strategies()` (prioritized before `Flux2ImageGenerator`), `discovery.IMAGE_ENGINES`, and `discovery.get_models_tree()`.
  - Updated JSON Schemas (`schemas/image_spec.json`, `schemas/scenario.json`, `schemas/requests/image_generate.json`, `schemas/requests/media_get_models.json`, `schemas/requests/media_get_samplers.json`, `schemas/requests/media_get_loras.json`, `schemas/responses/image_generate.json`, `schemas/responses/media_get_models.json`) to add `krea2` and forbid `guidance` when `engine == "krea2"`. Also added missing `sdxl-comfy` and `hunyuan` enum values to `media_get_loras.json` and `media_get_samplers.json`.
  - Added unit test suite `tests/test_10_krea2_engine.py` covering factory registration, Turbo/Raw profile resolution, safetensors classification isolation, workflow graph construction, LoRA chaining, inpainting, and schema validation.

### Fixed
- Removed duplicate `allow_unclassified_loras` class attribute declarations in `Flux1ImageGenerator`.

## [0.18.0] - 2026-11-02 (AI-18)

### Added
- **HunyuanVideo 1.5 Video Generator (`hunyuan`)**:
  - Implemented `HunyuanVideoGenerator(BaseVideoGenerator)` communicating with ComfyUI.
  - Configures `DualCLIPLoader` (`type="hunyuan_video_15"` combining `Qwen-2.5-VL-7B` and `ByT5-small` glyph text encoders), `UNETLoader`, `VAELoader`, `CLIPVisionLoader` (SigLIP), and `HunyuanVideo15ImageToVideo` 32-channel latent conditioning.
  - Implemented ModelSamplingSD3 (`shift=7.0`), dynamic LoRA chaining via `LoraLoaderModelOnly`, `KSampler`, and `VAEDecode`.
  - Added temporal frame quantization to nearest $4k+1$ step (`temporal_stride=4`, `spatial_stride=16`, `default_fps=24`, `native_horizon_frames=81`, `max_frames=129`).
  - Native 5D latent video block chaining and tail frame slicing via `LatentCut` and `ImageFromBatch`.
- **SDXL ComfyUI Image Generator (`sdxl-comfy`)**:
  - Implemented `SdxlComfyImageGenerator(BaseImageGenerator)` communicating with ComfyUI checkpoint loader (`spatial_stride=64`, `default_cfg=7.0`).
  - Supports `txt2img` via `EmptyLatentImage`, `img2img` via `LoadImage` + `VAEEncode`, and `inpaint` via `LoadImageMask` + `SetLatentNoiseMask`.
  - Dedicated LoRA discovery and chaining in ComfyUI (`models/loras/`) strictly isolated from Automatic1111.
  - Added `test_09_hunyuan_and_sdxl_comfy.py` unit test suite covering schema validation, factory instantiation, LoRA chaining, frame snapping, and workflow generation.

### Changed
- **Pure Strategy-Driven Architecture & Parameter Encapsulation**:
  - Moved default hyperparameters (`default_cfg`, `default_guidance`, `default_steps`, `default_sampler`, `default_scheduler`), spatial/temporal strides, and native horizon frames into strategy class attributes across all image and video generators.
  - Replaced procedural engine checks and ad-hoc `if/elif` branches in `image_engine.py` with direct delegation to `IMAGE_GENERATOR_REGISTRY` and strategy attributes.
  - Removed all hidden engine synonyms and aliases (e.g. mapping `flux` to `flux1`); unknown engines fail immediately with explicit allowed values.
  - Polymorphic `get_samplers(cls, model: str = "")` on all strategy classes; `discovery.get_samplers_for_model()` delegates directly to strategy without engine `if/elif` branches.
  - Strategy-level LoRA policy encapsulation (`allow_unclassified_loras: bool`); `discovery.get_loras_for_model()` delegates compatibility checks directly to `gen_cls.matches_lora()`.
  - Replaced engine name string prefix checks (`b_engine_raw.startswith("wan")`) in `video_pipeline.py` with `get_video_generator_class().native_horizon_frames` and `snap_dimensions()`.

## [0.17.0] - 2026-11-01 (AI-17)

### Added
- **Polymorphic Strategy Architecture for Model & LoRA Classification**:
  - Replaced procedural magic-number architecture detection in `lora_inspector.py` and `discovery.py` with polymorphic Object-Oriented Strategy methods on `BaseGenerator` (`matches_model()`, `matches_lora()`, `resolve_components()`).
  - Added centralized strategy query provider `get_model_strategies()` in `core.generators.factory`.
  - Added dedicated unit test suite `tests/test_strategy_profiles.py` verifying profile resolution, strategy classification, and workflow generation.

### Fixed
- **FLUX.2 Model & Text Encoder Profile Resolution**:
  - Added dynamic model profile resolution in `Flux2ImageGenerator` covering `dev` (Mistral 3, dim 15360, 28 steps), `klein_9b` (Qwen 3 8B, dim 12288, 4 steps), and `klein_4b` (Qwen 3 4B, dim 7680, 4 steps).
  - Fixed `RuntimeError: mat1 and mat2 shapes cannot be multiplied (4096 and 15360)` when generating with `flux2_dev_fp8mixed.safetensors` by automatically injecting `mistral_3_small_flux2_bf16.safetensors` into ComfyUI `CLIPLoader`.
  - Fixed inverted QKV hidden dimension check (`in_dim == 3072`) in `lora_inspector.py` that caused all FLUX.1 Dev models (`flux1-dev.safetensors`) to be falsely classified as `flux2`. FLUX.1 Dev models are now strictly identified by 19 double blocks, 4096-dim text projection, and 64-dim image patches.
  - Fixed false-positive classification of HunyuanVideo models (`hunyuanvideo1.5_720p_i2v_fp16.safetensors`) as `sd15` by isolating Hunyuan video DiT checks.

## [0.16.0] - 2026-10-30 (AI-16)

### Added
- **Temporal & Spatial Multipliers (`fps_multiplier`, `size_multiplier`)**:
  - Added support for `fps_multiplier` (integer $\ge 1$, min 1, max 8) for temporal frame interpolation using ComfyUI `RIFE VFI` (`rife47.pth`). Enforcing integer multipliers guarantees that 100% of diffusion ground-truth frames remain intact without cadence judder.
  - Added support for `size_multiplier` (float $\ge 1.0$, min 1.0, max 4.0) for high-performance spatial upscaling using ComfyUI `ImageScale` (`lanczos`), snapped to 16px (Wan) or 32px (LTX) with 0 additional VRAM footprint.
  - Chaining Isolation: Latent tails (`-tail.latent`) and tail keyframe images (`-tail.png`) are strictly tapped prior to VFI and upscaling directly from native unscaled latents and decoded pixels, preventing recursive interpolation or scaling degradation across sequential blocks.
  - Added `8`, `12`, and `48` to `fps` enum in `schemas/scenario.json` to support 12fps base generation and 48fps high-motion output.
- **Frame-Based Window Limits (`ENGINE_MAX_FRAMES`)**:
  - Replaced hardcoded wall-clock second limits with hardware/architecture frame limits: `97` frames for `wan-fast`/`wan-full` and `385` frames for `ltx`.
  - Dynamic limit duration in seconds is now calculated dynamically as $	ext{limit\_sec} = (N_{	ext{max}} - 1) / 	ext{fps}$ (e.g. 8.0s at 12 fps and 6.0s at 16 fps for Wan; 16.0s at 24 fps for LTX).
  - Pre-flight timing validation and runtime window warnings now report exact frame counts and framerate context.

### Added
- **ComfyUI Event Loop Resilience & Unresponsiveness Grace Period**:
  - Implemented 300-second (5-minute) unresponsiveness grace period in `comfy_client.wait_for_prompt()` for heavy GPU, VAE decoding, RIFE VFI, and Lanczos scaling workloads.
  - Strict decoupling of HTTP socket read timeouts from task queue status (`queue_fetch_ok` flag): temporary network lag no longer triggers false positive prompt disappearance or premature failures.
  - Relaxed active GPU polling interval from 0.5s to 2.0s to eliminate aiohttp event loop starvation, and increased single-request socket timeouts from 5s to 20s.
  - Added direct filesystem output fallback in `BaseVideoGenerator._execute_comfy_workflow()` to verify `-core.mp4` presence in `COMFY_OUTPUT_DIR` before reporting failure.

### Changed
- Updated `VideoRequest` with `fps_multiplier` and `size_multiplier`.
- Updated `WanFastVideoGenerator`, `WanFullVideoGenerator`, and `LtxVideoGenerator` ComfyUI workflow builders to integrate `RIFE VFI` (with explicit `dtype: "float32"` and `torch_compile: False`) and `ImageScale` (with `crop: "disabled"`) into core clip post-processing.
- Updated documentation in `docs/RULES.md` (Rule 6), `docs/MEDIA_MCP_KNOWLEDGE_BASE.md` (Defect 15 & 16), `README.md`, and `.agents/skills/video-scenario/SKILL.md`.

## [0.15.0] - 2026-10-28 (AI-15)

### Added
- **LTX In-Canvas Latent Prefix Conditioning (`LTXLatentPrefixToVideo`)**:
  - Implemented custom ComfyUI node `LTXLatentPrefixToVideo` in `custom_nodes/ComfyUI-MediaMCP/ltx_latent_nodes.py` to replace the flawed `LTXVAddLatentGuide` + `LTXVCropGuides` pattern.
  - Directly injects prefix latent frames into the canvas (`samples[:, :, :k] = prefix_latent`) and locks them with Diffusion Forcing denoise mask (`noise_mask[:, :, :k] = 0.0`), preventing canvas collapse to white noise and eliminating temporal drift.
  - Automatically matches spatial dimensions (downscale factor 32) and coordinates post-diffusion color stabilization with `LTXVAdainLatent`.
- **Wan Fast-Mode Guard & Auto-Routing**:
  - Added intelligent auto-routing in `WanFastVideoGenerator`: when `steps > 8` or `cfg > 2.0` are requested, the engine detects that 4-step consistency LoRAs (Lightx2v) cannot be over-sampled and automatically routes execution to `WanFullVideoGenerator` (`wan-full`), running pure High/Low Noise UNets safely without burning latents.

### Changed
- Refactored `LtxVideoGenerator` workflow to utilize in-canvas `LTXLatentPrefixToVideo` while preserving `LTXVCropGuides` strictly for end keyframe conditioning.
- Synchronized repository engineering rules in `docs/RULES.md` and added Defect 14 in `docs/MEDIA_MCP_KNOWLEDGE_BASE.md`.

## [0.14.0] - 2026-10-28 (AI-14)

### Added
- **CLI Version Flag (`--version`, `-v`)**:
  - Added standalone version inquiry flags `bin/cli.cmd --version` and `-v` operating without configuration requirements.
  - Introduced central `__version__ = "0.14.0"` in `src/core/__init__.py` and synchronized `pyproject.toml`.
  - Added comprehensive version parity test asserting exact equality across CLI output, `core.__version__`, `pyproject.toml`, and `CHANGELOG.md`.
- **First-Last Frame Conditioning (`end_image`)**:
  - Implemented bidirectional conditioning for video scenario blocks across Wan 2.2 (`WanFirstLastFrameToVideo` in 1-frame mode and `WanLatentPrefixToVideo` with 4-channel binary subframe mask in 5D prefix mode) and LTX-2.3 (`LTXVAddGuide` with `euler_ancestral`).
  - Added support for dynamic runtime references:
    - `"image_path": "$start"`: performs img2img relative to the block's initial keyframe (`anchor_image` for Block 1, or previous block's `-tail.png`).
    - `"image_path": "$anchor"`: performs img2img relative to the scene's base `anchor_image`.
    - `"keyframe_path": "$start"` / `"$anchor"`: directly reuses the existing frame without invoking image generation.
  - Spec literals preservation: preserved literal strings `"$start"` and `"$anchor"` in serialized `*-spec.json` files to ensure idempotent re-runs without stale transient file paths.
  - Tail image extraction contract: `-tail.png` is now extracted directly from `vae_decode` (`ImageFromBatch` + `SaveImage`) across all non-final blocks (`save_tail_image = not is_last`) regardless of `overlap` value.
- **Documentation & Knowledge Base**:
  - Added Section 14 to `MEDIA_MCP_KNOWLEDGE_BASE.md`: in-depth mathematical analysis of phase cancellation and dissolve noise in LTX-2.3 token guides vs Wan 2.2 36-channel concat inpainting, complete with decision matrix.
  - Updated `video-scenario` skill with runtime references and First-Last Frame best practices.

### Changed
- Switched default LTX-Video sampler from deterministic `euler` to stochastic `euler_ancestral` to allow smooth guidance token adaptation without rigid freeze.

## [0.13.0] - 2026-10-27 (AI-13)

### Added
- **Hierarchical Breadcrumb Error Formatting**:
  - Implemented nested try/except blocks across scenario execution layers (`scenario`, `scene`, `anchor_image`, `block`, FFmpeg `assembly`).
  - Standardized error schema: `failed scenario '<scenario>': scene #N ('<scene>'): block #M ('<block>'): failed video/anchor_image: <cause>`.
- **Pre-Flight Anchor & Aspect Ratio Validation**:
  - Added pre-flight check requiring `prompt` when neither `keyframe_path` nor `image_path` is specified for anchor images.
  - Enforced disk file existence verification for `image_path` even when `fit='crop'` or other fit modes are requested.
- **Optional Prompt for Img2Img & Passive Crop Adaptation**:
  - Allowed `prompt` to be omitted in `schemas/requests/image_generate.json` when `image_path` is supplied.
  - When `image_path` with `fit='crop'` lacks prompt and mask, executed passive cropping via Lanczos and spec saving without empty-prompt diffusion.

### Fixed
- Removed duplicate `"Failed: "` prefix concatenation in `JobManager.fail_job`.

## [0.12.0] - 2026-10-23 (AI-12)

### Added
- **Asynchronous Token Pipeline**:
  - `video_generate` performs fast synchronous pre-flight validation and spec serialization, registers a job in `JobManager`, and returns a queued status token immediately.
  - Introduced dedicated single daemon worker thread with `queue.Queue` executing jobs in strict FIFO order under `_GPU_LOCK`.
- **Job Lifecycle & Management Tools**:
  - Added `media_get_job` and `media_remove_job` tools with canonical lifecycle statuses (`queued`, `running`, `completed`, `failed`, `cancelled`).
  - Added terminal status protection, skipping of cancelled queued jobs upon acquiring GPU lock, and prioritized eviction (`cancelled` -> `failed` -> `completed`).
- **Dry-Run Validation**:
  - Added optional `dry_run` flag to `video_generate` for instant full scenario and prompt validation without queuing GPU tasks.

### Changed
- **CLI Architecture**:
  - Replaced blocking CLI execution with `PollWaitJobStrategy` featuring live progress polling on stderr and clean Ctrl+C GPU interruption.
  - Removed deprecated `video_validate` and obsolete `REPO_DIR` references.

## [0.11.0] - 2026-10-17 (AI-11)

### Added
- **Latent AdaIN Normalization & Color Stabilization**:
  - Implemented custom node `LTXVAdainLatent` in `ComfyUI-MediaMCP` supporting 4D and 5D latent tensors.
  - Implemented two-stage graph AdaIN normalization (`stage1_adain_core` and `stage2_adain_core`) for Wan generators (`wan-fast`, `wan-full`).
  - Added Latent AdaIN color normalization to `WanLatentPrefixRestore`.
- **Native LTX-2.3 Latent Guides**:
  - Configured 5D latent prefix conditioning via `LTXVAddLatentGuide` + `LTXVCropGuides` + `LTXVAdainLatent`.
  - Added automatic Distilled LoRA strength scaling: `0.7` with `euler_ancestral` in distilled mode (`cfg <= 1.5`), `0.2` with `euler` in full guidance mode (`cfg > 1.5`).
  - Implemented LTX 1-frame mode using `LTXVPreprocess(img_compression=33)` + `LTXVImgToVideoInplace(strength=0.9)`.
- **Immutable Per-Engine Duration Limits**:
  - Enforced strict immutable limits: `6.0s` for Wan (`wan-fast`/`wan-full`) and `16.0s` for LTX (`ltx`).

## [0.10.0] - 2026-10-17 (AI-10)

### Added
- **Modular Test Suites**:
  - Replaced monolithic test script with targeted suites: `test_discovery.py`, `test_image_pipeline.py`, `test_mcp_and_cli.py`, `test_schemas.py`, and `test_video_pipeline.py`.
- **Comprehensive Documentation Suite (`docs/`)**:
  - Added `ARCHITECTURE.md`, `ARTIFACTS_AND_NAMING.md`, `CLIENT_INTEGRATION.md`, `IMAGE_PIPELINE.md`, `MODELS_AND_ENGINES.md`, `NETWORK_AND_QUEUE.md`, `SCENARIO_DESIGN.md`, and `RULES.md`.
- **Packaging & Core Hardening**:
  - Added `pyproject.toml`.
  - Hardened LoRA inspection, trigger discovery, and binary safetensors header parsing without torch dependency.

## [0.9.0] - 2026-10-17 (AI-9)

### Added
- **HTTP Keep-Alive Connection Pooling**:
  - Replaced unpooled `urllib.request.urlopen` with persistent `requests.Session()` with connection pooling for ComfyUI and Automatic1111 backends, eliminating Windows localhost socket churn.
  - Added mandatory `s.trust_env = False` to bypass environment/sandbox proxy resolution for `127.0.0.1`.
- **Active ComfyUI Queue Tracking**:
  - Implemented lifecycle tracking (`queue_pending` -> `queue_running` -> `/history`) in `wait_for_prompt()`, preventing timeout exhaustion during long backend queues.
- **GPU Mutex Lock**:
  - Added global `_GPU_LOCK` in `src/core/tools.py` ensuring serialization between A1111 and ComfyUI generation calls to prevent concurrent VRAM contention.

## [0.8.0] - 2026-10-16 (AI-8)

### Added
- **Strict Configuration Enforcement**:
  - Eliminated heuristic auto-discovery of configuration in CWD; configuration is strictly required via `--config` or `MEDIA_CONFIG`.
- **POSIX Path Unification**:
  - Standardized all internal path handling and JSON serialization on `pathlib.Path.resolve().as_posix()`, eliminating escaped double backslashes on Windows.
- **Interactive CLI `--help`**:
  - Added dynamic schema formatter generating parameter tables, types, and constraints for CLI users.
- **Cross-Platform Launchers**:
  - Added standard launchers in `bin/` (`cli.cmd`, `cli.sh`, `run_media_stdio.*`, `run_media_sse.*`).

## [0.7.0] - 2026-10-16 (AI-7)

### Added
- **Inpainting Masks & Auto-Dimensions**:
  - Added continuous grayscale mask support across SDXL, FLUX.1, and FLUX.2 Klein (via `SplitSigmasDenoise`).
  - Added native dimension calculation targeting ~1.0 MP optimal diffusion size for img2img.
- **Fit Modes (`crop` | `outpaint`)**:
  - Added pure PIL crop and outpaint strategies with automatic feathered gradient masks.
- **Keyframe Path Decoupling**:
  - Decoupled pre-existing `keyframe_path` from scenario root overrides; normalized denoise to 1.0 for pure txt2img.

## [0.6.0] - 2026-10-16 (AI-6)

### Added
- **Img2Img Support in Core Tools**:
  - Added optional `image_path` and `denoise` parameters to `image_generate` across A1111 and ComfyUI FLUX.1 / FLUX.2.
  - Streamlined scenario `anchor_image` schema to shot-level overrides (`prompt`, `negative_prompt`, `image_path`, `denoise`, `seed`, `loras`).
  - Implemented union merge for LoRAs between global scenario image and shot anchor.

## [0.5.0] - 2026-10-16 (AI-5)

### Changed
- **Unified Engine Architecture**:
  - Streamlined architecture into a single unified engine with transport-agnostic tools dispatch (CLI, Stdio MCP, SSE).
  - Enforced canonical JSON Schema contracts, strict `scenario_path` resolution, and standard run prefix naming (`-final.png`, `-final.mp4`, `-spec.json`).
  - Added regex pattern filtering in `media_get_loras`.

## [0.4.0] - 2026-10-16 (AI-4)

### Added
- **Centralized JSON Schema Validation**:
  - Consolidated schemas under `schemas/` with strict Draft 2020-12 validation and conditional engine rules (`sdxl`, `flux1`, `flux2`, `wan-fast`, `wan`, `ltx`).
- **Dynamic Timing Validation**:
  - Enforced `overlap_duration < clip_duration` and `prefix_duration + clip_duration < max_duration` inside montage scenes.

### Removed
- **Zero Legacy Code Cleanup**:
  - Removed obsolete video slicing routines, VHS_LoadVideoPath, dead config fields, and unused client helper methods.

## [0.3.0] - 2026-10-16 (AI-3)

### Added
- **Generator Factory Architecture**:
  - Introduced polymorphic `BaseGenerator`, `BaseImageGenerator`, `BaseVideoGenerator`, and `GeneratorFactory`.
  - Added implementations for SDXL, FLUX.1, FLUX.2 Klein, Wan 2.2 Fast, Wan 2.2 Full, and LTX-2.3 22B.
- **True Forced Prefix Conditioning & Latent-Chaining**:
  - Added custom nodes `WanLatentPrefixToVideo`, `WanLatentPrefixLock`, and `WanLatentPrefixRestore`.
  - Supported 1-frame tail keyframe chaining (`overlap: 0.0`) and 5D latent chaining (`overlap > 0`).
- **Lossless Stream-Copy Assembly**:
  - Added ComfyUI `ImageFromBatch` slicing and instant FFmpeg `-c copy` concatenation.
  - Enforced canonical hyphenated naming standard: `YYYYMMDD-HHMMSS-{hash6}-{suffix}.ext`.

## [0.2.0] - 2026-10-14 (AI-2)

### Added
- **Config Portability & Launchers**:
  - Replaced hardcoded paths with portable hierarchical configuration resolution.
- **Unified Status & Emergency Interrupt**:
  - Implemented `media_get_status` and `media_interrupt` circuit breaker halting Python scenario loops and signaling backend cancellation.
- **Temporal Deflicker & Chroma Stabilization**:
  - Added FFmpeg `deflicker` and `tmidequalizer` filters for intra-scene prefix block concatenation.
- **Anti-Timeout Heartbeat Streaming**:
  - Added periodic progress heartbeat notifications during long video diffusion runs.

## [0.1.0] - 2026-10-14 (AI-1)

### Added
- **Initial Production Pipeline Alignment**:
  - Aligned FLUX.2 Klein modular graph (`KSamplerSelect` + `Flux2Scheduler` + `BasicGuider` + `SamplerCustomAdvanced`) with verified ComfyUI nodes.
  - Aligned Wan 2.2 dual-noise distilled pipeline (high/low noise models + LoRAs + prefix conditioning).
