# Движки генерации, модели и LoRA (Models, Engines & LoRA Guide)

Документ содержит подробный обзор поддерживаемых нейросетевых архитектур (`sdxl`, `sdxl-comfy`, `flux1`, `flux2`, `krea2`, `wan-fast`, `wan-full`, `ltx`, `hunyuan`), автоматической классификации по заголовкам `.safetensors`, бандлов Wan 2.2 и правил совместимости LoRA.

---

## 1. Сравнительный анализ поддерживаемых движков

В `media_mcp` интегрированы два семейства бэкендов: **Automatic1111 WebUI** (для моделей SD 1.5, SDXL, Pony) и **ComfyUI** (для Flow Matching DiT: FLUX.1, FLUX.2, Wan 2.2 и LTX-Video). Во всех запросах параметры `engine` и `model` являются **строго обязательными**.

| Движок (`engine`) | Бэкенд | Архитектура нейросети | Шаги / Сэмплер | Guidance / CFG | Назначение и сильные стороны |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`sdxl`** | A1111 | UNet + dual CLIP (OpenCLIP + CLIP ViT-L) | 20–30 шагов<br>Euler a / DPM++ 2M Karras | `cfg = 5.0–7.0`<br>(дефолт: `5.5`) | Максимальная верность персонажным LoRA (Pony, Illustrious, SDXL), точный контроль анатомии и костюмов. |
| **`sdxl-comfy`** | ComfyUI | SDXL UNet + dual CLIP через ComfyUI | 20–30 шагов<br>euler / dpmpp_2m | `cfg = 5.0–7.0` | SDXL/Pony без Automatic1111: те же LoRA и модели, нативные ноды ComfyUI. |
| **`krea2`** | ComfyUI | Krea 2 DiT (Qwen3-VL text encoder) | Turbo: 8 шагов<br>Raw: 50 шагов | Turbo `cfg = 1.0`<br>Raw `cfg = 3.5` | Профиль выбирается по токену `raw`/`base` в имени файла, иначе Turbo. |
| **`flux1`** | ComfyUI | 12B Rectified Flow Matching DiT (3072 dim) | 20–30 шагов<br>euler | `guidance = 3.5`<br>(Distilled) | Фотореализм кожи, сложная многообъектная композиция, точный рендеринг текста. |
| **`flux2`** | ComfyUI | Flow Matching DiT (FLUX.2 dev 6144 dim / Klein 9B 4096 dim / Klein 4B 3072 dim) | distilled: 4 шага<br>base (токен `base` в имени): 20 шагов, `CFGGuider`<br>euler | distilled `guidance = 3.5`<br>base `cfg = 5.0` | Высокая скорость, нецензурированные модели семейства FLUX.2 Klein, поддержка специализированных FLUX.2 LoRA. |
| **`wan-fast`** | ComfyUI | 14B Spatiotemporal Dual-Expert DiT + LightX2V 4-Step LoRA | 4 шага (2+2)<br>euler | `cfg = 1.0` | **Продакшн-движок видео по умолчанию.** Ультра-быстрый рендеринг с двухфазным переключением экспертов (`high_noise` $\to$ `low_noise`). |
| **`wan-full`** | ComfyUI | 14B Spatiotemporal Dual-Expert DiT (Full Steps) | 20–30 шагов (10+10)<br>euler | `cfg = 3.5`<br>+ Temporal Ramp | Референсный кинематографический видеорендеринг максимальной детализации без ускоряющих дистилляционных LoRA. |
| **`ltx`** | ComfyUI | LTX-Video DiT | 25 шагов (проход 1) + 3 сигмы (проход 2)<br>euler_ancestral / gradient_estimation | `cfg = 1.0` (distilled LoRA 0.7) | Двухпроходный рецепт (половинное разрешение → `LTXVLatentUpsampler` x2), аудио-латент, размер кратен 64. Видеомодель с $8\times$ временным сжатием VAE. Латентная сцепка не поддерживается. |
| **`hunyuan`** | ComfyUI | HunyuanVideo 1.5 I2V | см. `schemas/scenario.json` | — | Видео с пост-обработкой RIFE и масштабированием. Латентная сцепка (`overlap > 0`): хвостовой латент предыдущего блока закрепляется в холсте и подаётся в I2V-кондишенинг нодой `HunyuanLatentPrefixToVideo` (без VAE-перекодирования) и выравнивается `LTXVAdainLatent`; при `overlap == 0` блоки сцепляются через хвостовое изображение. |

---

## 2. Автоматическая классификация моделей и бандлы Wan 2.2 (`discovery.py`)

### Бинарная инспекция `.safetensors` (`<0.5ms` на файл):
Вместо ненадёжного угадывания архитектуры только по подстрокам в имени файла, модуль `src/core/lora_inspector.py` (`read_safetensors_header` и `detect_checkpoint_engine`) читает JSON-заголовок `.safetensors` и анализирует ключи и размерности тензоров:
- Семейство FLUX различается по структуре (значения сняты с реальных чекпоинтов): **FLUX.1** — hidden `3072`, double-блоки `0..18`, single `0..37`; **FLUX.2 Klein 4B** — `3072`, double `0..4`, single `0..19`; **Klein 9B** — `4096`, `0..7` / `0..23`; **FLUX.2 dev** — `6144`, `0..7` / `0..47`. Модели и LoRA FLUX.2 дополнительно содержат тензоры `*stream_modulation*`.
- **`krea2`** определяется по ключам `blocks.N.attn.{gate,wq,wk,wv,wo}` и `txtfusion.*`; LoRA — в форматах kohya (`lora_unet_blocks_N_attn_*`), ComfyUI/LoKr (`diffusion_model.blocks.N.attn.*`) и diffusers (`transformer.text_fusion.*`).
- Эвристики по имени файла используются только как запасной вариант и сравнивают **токены**, а не подстроки (`xlabs` не считается SDXL, `swan` — Wan, `_f16` — `_f1`).
- Имя LoRA в ответе `media_get_loras` — путь относительно каталога `loras` с `/` как разделителем и без суффикса `.safetensors` (подпапки сохраняются, точки в имени не обрезаются); это же имя принимается в поле `loras[].name`.
- Наличие `patch_embedding.weight` (5D conv) идентифицирует семейство **Wan 2.2** (`wan`).
- Наличие `adaln_single`, `patchify_proj` или `transformer_blocks.0.attn1` вместе с `caption_projection` идентифицирует **`ltx`** (одиночный `scale_shift_table` не признак: он есть и в аудио-моделях ACE-Step).
- Наличие `conditioner.embedders.1` идентифицирует **`sdxl`**.

### Группировка парных моделей Wan 2.2 (`high_noise` + `low_noise`):
Архитектура Wan 2.2 I2V использует два раздельных эксперта: `high_noise` (первая половина шагов) и `low_noise` (вторая половина шагов).
- Инструмент `media_get_models` автоматически находит парные файлы на диске (например, `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` и `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors`) и возвращает их как **единый канонический идентификатор бандла**:
  `wan2.2_i2v_14B_fp8_scaled.safetensors` (только если оба файла реально присутствуют на диске).
- При запуске `video_generate` функция `discovery.resolve_wan_model_bundle(model)` автоматически разрешает каноническое имя бандла обратно в пару `(high_file, low_file)` для нод `UNETLoader`.

---

## 3. Архитектурная совместимость и инспекция LoRA (`media_get_loras`)

### Главное правило проекта:
> **Активный чекпоинт/модель является первичным.** Категорически запрещено переключать базовую модель ради того, чтобы «подогнать» её под желаемую LoRA. LoRA выбирается строго под архитектуру текущей модели.

```mermaid
graph TD
    subgraph SDXL_Family["Семейство SDXL / Pony"]
        SDXL_M["Модель: SDXL / Pony"]
        SDXL_L["LoRA: SDXL / Pony"]
        SDXL_M <-->|Совместимо| SDXL_L
    end

    subgraph FLUX1_Family["Семейство FLUX.1 (4096 dim)"]
        F1_M["Модель: FLUX.1 Dev"]
        F1_L["LoRA: FLUX.1"]
        F1_M <-->|Совместимо| F1_L
    end

    subgraph FLUX2_Family["Семейство FLUX.2 Klein (3072 dim)"]
        F2_M["Модель: FLUX.2 Klein 9B"]
        F2_L["LoRA: FLUX.2"]
        F2_M <-->|Совместимо| F2_L
    end

    subgraph Video_Family["Видеомодели (Wan 2.2 / LTX)"]
        WAN_M["Модель: Wan 2.2 / LTX"]
        WAN_L["LoRA: Wan / LTX"]
        WAN_M <-->|Совместимо| WAN_L
    end

    F1_L x--x|НЕСОВМЕСТИМО: 4096 vs 3072| F2_M
    SDXL_L x--x|НЕСОВМЕСТИМО: UNet vs DiT| F1_M
```

### Извлечение триггерных слов для A1111 и ComfyUI:
Инспектор `inspect_lora_file` извлекает триггерные слова для всех движков (`sdxl`, `sdxl-comfy`, `flux1`, `flux2`, `krea2`, `wan-fast`, `wan-full`, `ltx`, `hunyuan`) из двух источников:
1. Метаданные `__metadata__` внутри `.safetensors` (`ss_tag_frequency`, `modelspec.trigger_phrase`, `trigger_words`, `activation_text`).
2. Соседние sidecar-файлы в каталоге `loras/` (`<stem>.json`, `<stem>.civitai.info`, `<name>.civitai.info` — поля `trainedWords`, `activation text`, `triggerWords`).

### Поиск по регулярному выражению (`pattern` в `media_get_loras`):
Параметр `pattern` (регистронезависимый Python regex) сопоставляется одновременно с именем LoRA и со списком всех её триггерных слов.
