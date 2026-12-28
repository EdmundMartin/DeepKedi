# DeepKedi Multimodal Plan: Standalone Image/Text Embeddings → DeepKedi-404M-VL

This document captures the end-to-end roadmap for building, benchmarking, releasing, and integrating **DeepKedi-Embed-Base** (`161M` total / `93M` vision, `d=768`) — designed to train locally on an **AMD Radeon 890M (15.4 GB VRAM, PyTorch ROCm)** and serve **both** as a standalone image/text embedding model and as the vision backbone for a multimodal **DeepKedi-404M-A149M-VL** release (without modifying the existing text-only `DeepKedi-404M-A149M-Base-Preview` checkpoint).

---

## 1. Architecture Overview (`DeepKedi-Embed-Base`)

Implemented in `deepkedi/models/embeddings.py` (pure PyTorch + SDPA, zero CUDA-only ops):

* **Vision Encoder (`DeepKediVisionEncoder`, `93.22M` params)**
  * 12 layers, `d_model=768` (exact 1:1 match to `DeepKedi-404M-A149M`), 12 heads (`head_dim=64`), SwiGLU (`intermediate_size=2048`), `RMSNorm`, `QK-Norm`.
  * **Dynamic Axial 2D-RoPE:** Computes row/column rotary frequencies dynamically for any `(grid_h, grid_w)`. Enables zero-interpolation generalization from `256×256` to `384×384`, `512×512`, or rectangular aspect ratios.
  * **Dual Output Contract:**
    * `pooled_embed` (`[B, 768]`): SigLIP-style **Multihead Attention Pooling (MAP)** head trained with **Matryoshka Representation Learning (MRL)** at `[128, 256, 512, 768]` dims for standalone retrieval/search.
    * `get_vlm_features(pixel_values, layer_idx=-2, pixel_shuffle=K)`: Preserves the spatial patch grid from the penultimate layer and compresses `K×K` patches into dense visual tokens for Phase-2 VLM conditioning.
* **Text Encoder (`DeepKediTextEncoder`, `67.86M` params)**
  * 10 bidirectional layers, `d_model=640`, 10 heads, SwiGLU (`1728`), 1D-RoPE, `QK-Norm`, padding-invariant masked MAP pooling, `max_seq_len=128`.
  * Shares DeepKedi's 32K BPE tokenizer with factorized token embeddings (`32768 × 384 → 640`), read-only SVD warm-started from `release/DeepKedi-404M-A149M-Base-Preview`.
* **Training Objective:** Pairwise **SigLIP** sigmoid contrastive loss + **MRL** prefix supervision + **SigLIP-2 So400m Distillation** (relational cross-modal & intra-modal KL + training-only `768 → 1152` feature cosine alignment).

---

## 2. Phase 1 — Standalone Image/Text Embedding Model (In Progress)

### Step 1: Milestone 2 (`400K`) 4-Pillar Dataset + Offline SigLIP-2 Cache — **DONE**
Prepared via `prepare_embed_data_400k.ps1` (`deepkedi/data/embed_datamix.py`):

| Pillar | Share | Effective Rows | Verified HuggingFace Sources | Purpose |
| :--- | :---: | ---: | :--- | :--- |
| **1. `dense_web`** | 45.0% | 180,000 | `lmms-lab/LLaVA-ReCap-558K` (130K), `pixparse/cc3m-wds` (50K) | Broad open-vocab semantics & dense descriptions |
| **2. `human_photo`** | 25.0% | 100,000 | `lmms-lab/COCO-Caption` (40K), `lmms-lab/flickr30k` (30K), `the_cauldron/localized_narratives` (30K) | Clean multi-caption everyday photography |
| **3. `spatial_comp`** | 15.0% | 60,000 | `AKCIT/docci` (9.6K × 2 via shared `cache_idx`), `the_cauldron/localized_narratives` (40.8K) | Fine-grained spatial layout, color, counting, lighting |
| **4. `ocr_doc`** | 15.0% | 59,434 | `the_cauldron`: `textcaps` (21K), `chartqa` (15K), `ocrvqa` (12K), `docvqa` (9K), `ai2d` (2.4K) | Scene text, typography, charts, documents, diagrams |
| **Held-Out Val** | — | 1,500 | `COCO-Caption2017` (500), `AKCIT/docci` test (500), held-out `textcaps` (500) | Independent per-domain `R@1` / `R@5` tracking |

* **Disk footprint:** `389,834` unique JPEGs (`max_side=384`, sharded `≤1,000`/dir) + `1.68 GB` `float16` memmap cache from `google/siglip2-so400m-patch16-256` (`1152`-dim, **0 VRAM** during training).

### Step 2: Local `256×256` Base Training — **RUNNING**
Launched via `run_local_embed_base_400k.ps1`:

* **Config:** `base` (`161.07M`), single-pass `bs=128` + `--grad-checkpointing` (`--no-grad-cache`), `Muon+AdamW` (`lr=4e-4`, `muon_lr=8e-3`), `distill_w=1.5`, `bf16`, `8` epochs (`24,960` steps).
* **Hardware profile:** `~4.6 GB` peak VRAM / `15.4 GB`, `~4.1–5.0 pairs/s`, auto-evals & saves `checkpoint_best` / `checkpoint_latest` every `400` steps (`Ctrl+C` + `-Resume` safe).

### Step 3: Benchmarking & Standalone Model Release (`DeepKedi-Embed-Base-161M`)
1. **Benchmark Suite (`deepkedi/scripts/eval_embed_benchmarks.py`):**
   * **3-Domain Held-Out Retrieval + MRL Sweep (`128 / 256 / 512 / 768`):** `COCO-500`, `DOCCI-500`, `TextCaps-500`.
   * **Pure Zero-Shot Classification (0% overlap with train mix):** `CIFAR-10`, `CIFAR-100`, `STL-10`, `Oxford-IIIT Pets`, `Food-101`, `Flowers-102` (plus optional `ImageNet-1K`).
   * **Compositional & Document Extensions (optional):** `SugarCrepe` (attribute/relation swaps), `Urban1K` (long captions), `ViDoRe` (document RAG).
   * **Vision Backbone k-NN Probe:** Measures raw visual representation quality independent of text alignment to predict Phase-2 VLM transfer.
2. **Standalone Release Packaging (`release/DeepKedi-Embed-Base-161M/`):**
   * `model.safetensors` (~307 MB bf16), `embed_config.json`, `tokenizer/`, `BENCHMARKS.md`, and HF Model Card (`README.md`, Apache 2.0, crediting `google/siglip2-so400m-patch16-256` and 4-pillar sources).
   * Optional ecosystem exports: HuggingFace `trust_remote_code=True` (`AutoModel` + `AutoProcessor`) wrapper and `FP16`/`INT8` ONNX (`vision_encoder.onnx` + `text_encoder.onnx`).

---

## 3. Phase 1.5 — High-Resolution Adaptation (`384×384` or `512×512`)

Once bulk `256×256` training converges, dynamic **axial 2D-RoPE** allows adapting the exact same weights to higher resolution with a short fine-tune (`0.5–1` epoch) — no training from scratch:

| Tile Size | Patches / Tile | Effective Res (`2×2` AnyRes) | LLM Tokens (`5` tiles: `2×2` + global) | Data Requirement |
| :--- | :---: | :---: | :---: | :--- |
| **`256×256`** (Phase 1) | 256 | `512×512` | **`320`** (`2×2` shuffle → 64/tile) | Existing `data/embed_4pillar_400k` |
| **`384×384`** *(SmolVLM sweet spot)* | 576 | **`768×768`** | **`320`** (`3×3` shuffle → 64/tile)<br>or `720` (`2×2` shuffle → 144/tile) | **Works directly on existing `384px` JPEGs on disk!** |
| **`512×512`** *(dense PDFs / 1080p)* | 1,024 | **`1024×1024`** | **`320`** (`4×4` shuffle → 64/tile)<br>or `1,280` (`2×2` shuffle → 256/tile) | Dedicated high-res adaptation subset (`image_max_side=1024`: DocVQA, ChartQA, DOCCI, COCO, TextCaps) |

* **Recommended path:** Validate `256×256` first → optionally run a short **`384×384`** adaptation on the existing cache (zero new downloads!) or pull a targeted `30K–50K` `1024px` high-res subset for **`512×512`** adaptation if dense full-page PDF OCR is a top priority.

---

## 4. Phase 2 — Multimodal LLM Integration (`DeepKedi-404M-A149M-VL`)

Attaches the trained `DeepKediVisionEncoder` (`93M`, dropping the text encoder) to **`DeepKedi-404M-A149M-Base-Preview`** (`404M` total / `149M` active, `d_model=768`), yielding a `~500M` total / `~245M` active multimodal MoE LLM that fits comfortably inside `15.4 GB` VRAM.

### Architecture Wiring
1. **Minimal Non-Breaking LLM Hook (`deepkedi/models/transformer.py`):**
   * Add optional `inputs_embeds: torch.Tensor | None = None` to `DeepKediForCausalLM.forward()` and `generate()`.
2. **Vision Protocol Tokens (`deepkedi/tokenizer/protocol.py`):**
   * Register `<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>` (plus optional `<|tile_break|>` for AnyRes) using the existing `resize_token_embeddings`.
3. **Spatial-Compression Vision Projector (`~3–6M` params):**
   * `PixelShuffle(K×K)` + `RMSNorm` + 2-layer `SwiGLU` MLP mapping `K² × 768 → 768` (`d_llm`), outputting **`64` visual tokens per tile** regardless of whether tiles are `256` (`2×2`), `384` (`3×3`), or `512` (`4×4`).
4. **AnyRes Dynamic Tiling Preprocessor:**
   * Selects the closest aspect-ratio grid (`1×1`, `1×2`, `2×1`, `2×2`, up to `2×3`) + `1` global overview thumbnail.
   * Batches all tiles through `DeepKediVisionEncoder.get_vlm_features()` in one linear-cost forward pass (`64` tokens for simple photos; `320` tokens for a `2×2` high-res screenshot/document out of `2,048` context!).

### 2-Stage Local VLM Training (Radeon 890M)
* **Stage 1 — Vision-Language Alignment (~2–4 hrs local):**
  * **Freeze:** Both `DeepKediVisionEncoder` and `DeepKedi-404M-A149M`.
  * **Train:** Only the `~4M`-param Vision Projector on captioning pairs (`LLaVA-ReCap-558K` + `COCO` + `DOCCI` already cached locally!).
* **Stage 2 — Multimodal Instruction SFT (~4–8 hrs local):**
  * **Unfreeze:** Vision Projector + `DeepKedi-404M` LLM (optionally top 2–4 ViT layers at `0.1×` LR).
  * **Data Mix:** AnyRes visual instruction data (`the_cauldron`: `llava_instruct`, `docvqa`, `chartqa`, `ai2d`, `textcaps`, `vqav2`) **+ ~20–30% text SFT replay** (SmolTalk / Tulu-3 / Code / DeepKedi `<|think|>` + `<|tool_call|>` traces) so text reasoning and tool calling never regress.

---

## 5. Useful Commands

```powershell
# Benchmark checkpoint_best on CPU while GPU training continues:
.\.venv\Scripts\python.exe -m deepkedi.scripts.eval_embed_benchmarks `
    --checkpoint checkpoints/deepkedi_embed_base_400k/checkpoint_best `
    --mix-dir data/embed_4pillar_400k `
    --zero-shot cifar10 cifar100 stl10 pets `
    --max-zs-samples 1000 `
    --device cpu

# Pause & resume Phase-1 training anytime:
powershell -ExecutionPolicy Bypass -File .\run_local_embed_base_400k.ps1 -Resume

# Standalone image-text similarity + Phase-2 VLM token check:
.\.venv\Scripts\python.exe -m deepkedi.scripts.eval_embed `
    --checkpoint checkpoints/deepkedi_embed_base_400k/checkpoint_best `
    --images release/DeepKedi-404M-A149M-Base-Preview/deep_kedi.jpg `
    --texts "a cat" "a cyberpunk cat" "a red car" `
    --sigmoid
```
