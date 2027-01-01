# Kaden Code 31B

Resumable, part-by-part **QLoRA fine-tuning** and **sharded `Q4_0` `.tbin` v1.1** exporter (NOT GGUF) built on **`google/gemma-4-31B-it`** weights (Apache-2.0, **not** trained from scratch).

Every exported `.tbin` shard embeds the full 7-stage formal C++20 deep-thinking `<SYSTEM_DIRECTIVE>` (no Elo/GM roleplay labels) and `Kaden Code 31B` identity configuration directly inside its JSON metadata header (`meta["system_prompt"]` + `meta["system_prompt_sha256"]`).

## Verified Hardware Numbers (Honest Limits)
- **Base weights (`google/gemma-4-31B-it`):** `30.7B` dense parameters, BF16 **`~62.6 GB`** (`model-00001-of-00002.safetensors` is **`49.8 GB`**, `model-00002-of-00002.safetensors` is **`12.8 GB`**).
- **Exported Q4_0 `.tbin` v1.1 total:** **`~17.4 GB`** across **~10 shards** (`<= 1.85 GiB` each, under GitHub's `2 GB` Release asset limit).
- **Why free GitHub Actions cannot download/train 31B directly:** Free GitHub Actions CPU runners have `16 GB` RAM and `~14 GB` default disk (no GPU). Even the single `49.8 GB` safetensors shard exceeds free runner limits.
- **Recommended runtime:** Cloud GPU with **`>= 24–48 GB` VRAM** (e.g., **A100 40GB/80GB** or **L40S 48GB** via Colab Pro, RunPod, Lambda, or Hugging Face Jobs) and `>= 70 GB` free disk.

## Quick Start

1. **Direct shard-by-shard conversion to Q4_0 `.tbin` parts (with embedded directive):**
   ```bash
   python export_gemma4_31b_tbin_parts.py --base-model google/gemma-4-31B-it --out-prefix kaden-code-31b-q4
   ```
2. **Part-by-part resumable QLoRA training:**
   ```bash
   python qlora_kaden_code_31b.py --part 1 --steps-per-part 120 --out-prefix kaden-code-31b-q4
   python qlora_kaden_code_31b.py --part 2 --resume-from kaden-code-31b-q4_lora_part1 --steps-per-part 120 --export-tbin
   ```

## License & Attribution
- Base model weights: [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) (Apache-2.0).
- Conversational persona: **Kaden Code 31B** (embedded inside `.tbin` metadata and starter SFT dataset).
