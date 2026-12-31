# DeepKedi Phase 1.5 Plan: `512×512` High-Resolution Adaptation

Because `DeepKediVisionEncoder` (`93.22M` params, `d_model=768`) uses **dynamic axial 2D-RoPE** with zero fixed learned positional tables, adapting a converged `256×256` `DeepKedi-Embed-Base` checkpoint to **`512×512`** (`32×32 = 1,024` patches per image) requires **no training from scratch** — only a short **1–2 epoch** high-resolution adaptation pass.

---

## Step 1: Build a High-Resolution Adaptation Dataset (`~80K–100K` Pairs at `max_side=1024`)

* **Do not reuse the `384px` JPEGs** in `data/embed_4pillar_400k` — upscaling `384 → 512` adds zero real pixels.
* Stream a focused **`~100K` high-res mix (`image_max_side=1024`)** skewed toward domains with real fine detail and small text:
  * **~40% OCR, Documents, Charts & Diagrams:**
    * `DocVQA` (`9K` — native high-res document scans)
    * `ChartQA` (`15K` — charts & plots with small axis/legend text)
    * `TextCaps` (`15K` — natural scene text)
    * `OCR-VQA` (`8K` — book covers & typography)
    * `AI2D` (`2.4K` — labeled science diagrams)
  * **~30% High-Res Spatial & Contrasting Scenes:**
    * `AKCIT/docci` (`9.6K` — native `1536×2048` photos, `2×` upsampled via shared `cache_idx`)
    * `localized_narratives` (`15K`)
  * **~30% General Photography & Dense Captions:**
    * `COCO-Caption` (`15K`)
    * `Flickr30k` (`10K`)
    * `LLaVA-ReCap-558K` (`10K`)
* **Validation Split:** Save the same `1,500`-pair 3-domain held-out val set (`500` COCO-2017, `500` DOCCI Test, `500` TextCaps) at **`image_max_side=1024`**.
* **Cloud Packaging:** Pack into ~10 uncompressed `.tar` files (~4–6 GB) via `pack_and_push_embed_data.py` and push once to `edededdy/deepkedi-data-25b/embed_highres_100k` so RunPod pods unpack in ~15 seconds.

---

## Step 2: Teacher Strategy (Two Clean Options)

1. **Option A — High-Res Distillation with `google/siglip2-so400m-patch16-512` *(Highest OCR & spatial ceiling)*:**
   * Apache 2.0, exact **`512×512`, `patch_size=16` (`32×32 = 1,024` patches)** match to `DeepKedi-Embed-Base`.
   * Precompute the `~100K` `float16` memmap cache (`~430 MB`) using fast batched PyTorch tensor resize (bypassing slow single-threaded PIL resizing in `AutoProcessor`).
2. **Option B — Pure SigLIP + MRL Fine-Tune (`distill_weight = 0.0`) *(Zero teacher caching overhead)*:**
   * Because the `256×256` checkpoint already absorbed SigLIP-2's semantic space across 12 epochs, 1–2 epochs of pure SigLIP + MRL at low LR adapts 2D-RoPE cleanly to `512×512` with zero extra teacher cache step.

---

## Step 3: Short High-Res Adaptation Run (`--init-from` `256×256` `checkpoint_best`)

* **Code addition (`deepkedi/scripts/train_local_embed.py`):**
  * Add `--init-from <ckpt_dir>` to load `model.safetensors` from your converged `256×256` `checkpoint_best` into a fresh optimizer/schedule with `--image-size 512` (leaving the `256×256` release checkpoint untouched).
  * *(Optional multi-res bonus — SigLIP-2 NaFlex style: mix `20%` `256×256` + `80%` `512×512` batches so one checkpoint stays sharp at both resolutions.)*
* **Hyperparameters tuned for `1,024` patches/image (`4×` tokens vs. `256×256`):**
  * `--image-size 512 --grad-checkpointing` *(essential at `1,024` patches)*
  * **Batch size:**
    * RunPod `48 GB` (`A40` / `L40S`): `bs=128` single-pass (`~18–22 GB` VRAM)
    * Local Radeon 890M (`15.4 GB`): `micro=32 × 4 = 128` with GradCache
  * **Optimizer & LR:** `AdamW lr = 1e-4`, `weight_decay = 0.05`, `warmup = 100` steps → cosine decay to `1e-5`, **`2` epochs** (`~1,560` steps = `200K` pairs).
* **Estimated RunPod Wall-Clock & Cost:**
  * `NVIDIA A40` (`$0.59/hr`, ~20–25 pairs/s): **~2.2–2.8 hours (`~$1.30–$1.65`)**
  * `NVIDIA L40S` (`$1.09/hr`, ~35–45 pairs/s): **~1.3–1.6 hours (`~$1.50`)**

---

## Step 4: Head-to-Head Evaluation & Phase-2 AnyRes VLM Handoff

* **Evaluate `512×512` vs. `256×256`** via `deepkedi/scripts/eval_embed_benchmarks.py` on the `1024px`-backed val splits (`ocr_doc` / TextCaps, `spatial_comp` / DOCCI, `human_photo` / COCO), zero-shot classification (`STL-10`, `CIFAR-100`, `Pets`, `Food-101`), and `k-NN` vision probes. Expect the biggest gains on **`ocr_doc` (TextCaps)** and fine-detail **DOCCI**.
* **Phase-2 VLM (`DeepKedi-404M-A149M-VL`) AnyRes Tiling:**
  * Set `vlm_pixel_shuffle=4` (`32×32 → 8×8 = 64` visual tokens per `512×512` tile).
  * A `2×2` AnyRes grid + `1` global thumbnail delivers **`1,024×1,024` effective resolution** (crisp full-page PDFs, charts, and 1080p screenshots) in just **`320` LLM tokens** out of `DeepKedi-404M`'s `2,048` context window!
