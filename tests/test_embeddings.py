"""End-to-end tests for DeepKedi Phase-1 Image/Text Embedding Model (Standalone + VLM-Ready)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from safetensors.torch import save_file as save_safetensors

from deepkedi.data.image_text import (
    ImagePreprocessor,
    ImageTextCollator,
    LocalManifestImageTextDataset,
    SyntheticImageTextDataset,
)
from deepkedi.eval.retrieval import (
    DeepKediEmbedder,
    compute_retrieval_metrics,
)
from deepkedi.models.embeddings import (
    EMBED_PRESETS,
    DeepKediDualEncoder,
    DualEncoderConfig,
    build_embed_config,
    load_embed_checkpoint,
    save_embed_checkpoint,
    summarize_embed_presets,
)
from deepkedi.train.embed_trainer import (
    EmbedTrainConfig,
    _step_grad_cache,
    _step_standard,
    run_embed_training,
    warmstart_text_embeddings_from_llm,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32


class _SimpleWordTokenizer:
    """Deterministic zero-network tokenizer for fast unit tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self._word2id: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for w in text.lower().split():
            if w not in self._word2id:
                idx = 3 + (len(self._word2id) % (self.vocab_size - 3))
                self._word2id[w] = idx
            ids.append(self._word2id[w])
        return ids or [self.bos_id]


def test_presets_and_config_roundtrip(tmp_path: Path) -> None:
    rows = summarize_embed_presets(vocab_size=32768)
    assert [r["preset"] for r in rows] == list(EMBED_PRESETS)
    by_name = {r["preset"]: r for r in rows}

    # Check parameter budgets stay compact & strictly ordered
    assert by_name["tiny"]["total_params_M"] < by_name["nano"]["total_params_M"]
    assert by_name["nano"]["total_params_M"] < by_name["small"]["total_params_M"]
    assert by_name["small"]["total_params_M"] < by_name["base"]["total_params_M"]
    assert by_name["small"]["vlm_tokens"] == 64  # 256x256 / 16 -> 16x16 -> 2x2 pixel_shuffle -> 8x8

    cfg = build_embed_config("small", vocab_size=32768)
    cfg_path = tmp_path / "embed_config.json"
    cfg.save(cfg_path)
    loaded = DualEncoderConfig.load(cfg_path)
    assert loaded.to_dict() == cfg.to_dict()


def test_vision_2d_rope_variable_resolutions_and_vlm_features() -> None:
    cfg = build_embed_config("tiny", vocab_size=256, image_size=128)
    model = DeepKediDualEncoder(cfg).to(DEVICE).eval()

    with torch.no_grad():
        # Native square 128x128 -> 8x8 = 64 patches -> 4x4 = 16 VLM tokens
        x_sq = torch.randn(2, 3, 128, 128, device=DEVICE)
        out_sq = model.vision(x_sq, return_hidden_states=True)
        assert out_sq.patch_tokens.shape == (2, 64, cfg.vision.d_model)
        assert out_sq.grid_size == (8, 8)
        assert out_sq.pooled_embed.shape == (2, cfg.embed_dim)
        assert out_sq.hidden_states is not None and len(out_sq.hidden_states) == cfg.vision.n_layers
        norms = out_sq.pooled_embed.float().norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

        vlm_feats, vlm_grid = model.vision.get_vlm_features(x_sq, layer_idx=-2, pixel_shuffle=2)
        assert vlm_grid == (4, 4)
        assert vlm_feats.shape == (2, 16, cfg.vision.d_model * 4)

        # Variable rectangular aspect ratio 128x192 -> 8x12 = 96 patches -> 4x6 = 24 VLM tokens
        x_rect = torch.randn(1, 3, 128, 192, device=DEVICE)
        out_rect = model.vision(x_rect)
        assert out_rect.grid_size == (8, 12)
        assert out_rect.patch_tokens.shape == (1, 96, cfg.vision.d_model)
        vlm_rect, grid_rect = model.vision.get_vlm_features(x_rect, pixel_shuffle=2)
        assert grid_rect == (4, 6)
        assert vlm_rect.shape == (1, 24, cfg.vision.d_model * 4)


def test_text_padding_invariance_and_resize() -> None:
    cfg = build_embed_config("tiny", vocab_size=256, max_text_len=64)
    model = DeepKediDualEncoder(cfg).to(DEVICE).eval()

    ids_short = torch.tensor([[5, 12, 33, 9]], device=DEVICE)
    mask_short = torch.ones_like(ids_short, dtype=torch.bool)

    ids_padded = torch.tensor([[5, 12, 33, 9, 0, 0, 0, 0, 0, 0, 0, 0]], device=DEVICE)
    mask_padded = ids_padded != 0

    with torch.no_grad():
        e_short = model.encode_text(ids_short, attention_mask=mask_short)
        e_padded = model.encode_text(ids_padded, attention_mask=mask_padded)
    diff = (e_short - e_padded).abs().max().item()
    assert diff < 1e-4, f"Padding polluted text embedding: max abs diff = {diff}"

    # Vocabulary resize preserves existing embeddings
    model.text.resize_token_embeddings(300)
    assert model.cfg.text.vocab_size == 300
    with torch.no_grad():
        e_after = model.encode_text(ids_short, attention_mask=mask_short)
    assert torch.allclose(e_short, e_after, atol=1e-5)


def test_grad_cache_exact_gradient_parity() -> None:
    """GradCache over two micro-batches of 4 must match full-batch 8 gradients exactly."""
    torch.manual_seed(123)
    cfg = build_embed_config("tiny", vocab_size=128, image_size=64, max_text_len=16)
    m_full = DeepKediDualEncoder(cfg).to(DEVICE)
    m_gc = DeepKediDualEncoder(cfg).to(DEVICE)
    m_gc.load_state_dict(m_full.state_dict())

    pv = torch.randn(8, 3, 64, 64, device=DEVICE)
    ids = torch.randint(1, 128, (8, 12), device=DEVICE)
    mask = torch.ones_like(ids, dtype=torch.bool)
    captions = [f"unique caption {i}" for i in range(8)]
    pos_mask = torch.eye(8, dtype=torch.bool, device=DEVICE)

    # Full-batch baseline (fp32 for tight numerical comparison)
    train_cfg_full = EmbedTrainConfig(dtype="fp32", micro_batch_size=8, effective_batch_size=8, use_grad_cache=False)
    full_batch = {
        "pixel_values": pv,
        "input_ids": ids,
        "attention_mask": mask,
        "positive_mask": pos_mask,
        "captions": captions,
    }
    loss_full, _, _ = _step_standard(m_full, [full_batch], DEVICE, train_cfg_full)

    # GradCache split into two micro-batches of 4
    train_cfg_gc = EmbedTrainConfig(dtype="fp32", micro_batch_size=4, effective_batch_size=8, use_grad_cache=True)
    chunks = [
        {
            "pixel_values": pv[:4],
            "input_ids": ids[:4],
            "attention_mask": mask[:4],
            "positive_mask": torch.eye(4, dtype=torch.bool),
            "captions": captions[:4],
        },
        {
            "pixel_values": pv[4:],
            "input_ids": ids[4:],
            "attention_mask": mask[4:],
            "positive_mask": torch.eye(4, dtype=torch.bool),
            "captions": captions[4:],
        },
    ]
    loss_gc, _, _ = _step_grad_cache(m_gc, chunks, DEVICE, train_cfg_gc)

    assert abs(loss_full - loss_gc) < 1e-5, f"Loss mismatch: full={loss_full} vs gc={loss_gc}"

    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_gc.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        max_diff = (p1.grad - p2.grad).abs().max().item()
        assert max_diff < 1e-4, f"GradCache mismatch on {n1}: max_diff={max_diff}"


def test_distillation_and_offline_teacher_cache(tmp_path: Path) -> None:
    """Verify both relational and mismatched-dim feature distillation via offline cache."""
    # Create tiny local manifest with procedural PNG/npy? Use PIL if available, else test direct model forward
    cfg = build_embed_config("tiny", vocab_size=128, image_size=64, max_text_len=16)
    model = DeepKediDualEncoder(cfg).to(DEVICE)

    pv = torch.randn(4, 3, 64, 64, device=DEVICE)
    ids = torch.randint(1, 128, (4, 10), device=DEVICE)
    mask = torch.ones_like(ids, dtype=torch.bool)

    # Mismatched teacher dim (e.g., SigLIP-base 768 -> student 192)
    t_dim = 768
    t_img = torch.randn(4, t_dim, device=DEVICE)
    t_txt = torch.randn(4, t_dim, device=DEVICE)
    img_proj = torch.nn.Linear(cfg.embed_dim, t_dim, bias=False).to(DEVICE)
    txt_proj = torch.nn.Linear(cfg.embed_dim, t_dim, bias=False).to(DEVICE)

    with torch.amp.autocast(device_type=DEVICE.type, dtype=DTYPE, enabled=(DEVICE.type == "cuda")):
        out = model(
            pixel_values=pv,
            input_ids=ids,
            attention_mask=mask,
            compute_loss=True,
            teacher_image_embeds=t_img,
            teacher_text_embeds=t_txt,
            distill_weight=1.0,
            distill_rel_weight=1.0,
            distill_feat_weight=0.5,
            teacher_img_proj=img_proj,
            teacher_txt_proj=txt_proj,
        )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.distill_loss is not None and torch.isfinite(out.distill_loss)
    out.loss.backward()
    assert img_proj.weight.grad is not None and torch.isfinite(img_proj.weight.grad).all()
    assert model.vision.patch_embed.weight.grad is not None


def test_warmstart_text_embeddings_from_llm_svd_and_direct(tmp_path: Path) -> None:
    # Create a mock LLM safetensors file (read-only source)
    llm_dir = tmp_path / "mock_llm"
    llm_dir.mkdir()
    fake_llm_emb = torch.randn(256, 640)
    save_safetensors({"embed_tokens.weight": fake_llm_emb}, str(llm_dir / "model.safetensors"))

    # Case 1: Factorized text encoder (640 -> 128 via SVD)
    cfg = build_embed_config("tiny", vocab_size=256)
    cfg.text.token_embed_dim = 128
    model = DeepKediDualEncoder(cfg)
    info = warmstart_text_embeddings_from_llm(model, llm_dir)
    assert info["method"] == "svd_640_to_128"
    assert info["copied_tokens"] == 256
    assert torch.allclose(model.text.embed_tokens.weight[0], torch.zeros(128))

    # Case 2: Direct dimension match (640 -> 640)
    cfg2 = build_embed_config("tiny", vocab_size=256)
    cfg2.text.token_embed_dim = 640
    model2 = DeepKediDualEncoder(cfg2)
    info2 = warmstart_text_embeddings_from_llm(model2, llm_dir)
    assert info2["method"] == "direct_copy"
    assert torch.allclose(model2.text.embed_tokens.weight[1:], fake_llm_emb[1:], atol=1e-6)


@pytest.mark.parametrize("optimizer_name", ["adamw", "muon_adamw"])
def test_end_to_end_local_training_checkpoint_and_embedder(tmp_path: Path, optimizer_name: str) -> None:
    tok = _SimpleWordTokenizer(vocab_size=256)
    cfg = build_embed_config("tiny", vocab_size=tok.vocab_size, image_size=64, max_text_len=24)
    model = DeepKediDualEncoder(cfg)

    tf = ImagePreprocessor(image_size=64, train=False)
    train_ds = SyntheticImageTextDataset(num_samples=96, image_size=64, seed=11, transform=tf)
    val_ds = SyntheticImageTextDataset(num_samples=32, image_size=64, seed=99, transform=tf)
    collator = ImageTextCollator(tok, max_text_len=24)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collator)

    out_dir = tmp_path / f"run_{optimizer_name}"
    tcfg = EmbedTrainConfig(
        run_name=f"test-{optimizer_name}",
        output_dir=str(out_dir),
        micro_batch_size=16,
        effective_batch_size=32,
        use_grad_cache=True,
        max_steps=8,
        optimizer=optimizer_name,  # type: ignore[arg-type]
        learning_rate=1e-3,
        muon_lr=1e-2,
        dtype="bf16" if DEVICE.type == "cuda" else "fp32",
        log_interval=4,
        eval_interval=8,
        save_interval=8,
    )
    summary = run_embed_training(
        model=model,
        train_loader=train_loader,
        cfg=tcfg,
        device=DEVICE,
        val_loader=val_loader,
        verbose=False,
    )
    assert summary["steps_completed"] == 8
    assert "i2t_r1" in summary["final_val"]
    assert "mrl" in summary["final_val"]

    # Verify checkpoint round-trip parity
    ckpt_dir = Path(summary["final_checkpoint"])
    reloaded = load_embed_checkpoint(ckpt_dir, device=DEVICE).eval()
    model.eval()
    sample = train_ds[0]
    pv = sample["pixel_values"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        e1 = model.encode_image(pv)
        e2 = reloaded.encode_image(pv)
    assert torch.allclose(e1, e2, atol=1e-5)

    # Verify standalone DeepKediEmbedder API + MRL truncation + VLM feature extraction
    embedder = DeepKediEmbedder(reloaded, tok, device=DEVICE, dtype_name="fp32")  # type: ignore[arg-type]
    raw_imgs = [train_ds._render(train_ds.specs[i]) for i in range(3)]
    raw_txts = [train_ds.specs[i]["caption"] for i in range(3)]
    ie_64 = embedder.encode_images(raw_imgs, dim=64)
    te_64 = embedder.encode_texts(raw_txts, dim=64)
    assert ie_64.shape == (3, 64)
    assert te_64.shape == (3, 64)
    sims = embedder.similarity(raw_imgs, raw_txts, dim=64, apply_siglip_sigmoid=True)
    assert sims.shape == (3, 3)
    assert (sims >= 0.0).all() and (sims <= 1.0).all()

    vlm_feats, vlm_grid = embedder.extract_vlm_features(raw_imgs)
    assert vlm_grid == (2, 2)  # 64 / 16 = 4 -> 2x2 pixel_shuffle -> 2x2
    assert vlm_feats.shape == (3, 4, cfg.vision.d_model * 4)


def test_retrieval_metrics_duplicate_captions() -> None:
    # Identical embeddings for items 0 & 1 sharing the same caption must still score R@1 = 1.0
    vecs = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    m = compute_retrieval_metrics(vecs, vecs, captions=["cat", "cat", "dog"])
    assert m["i2t_r1"] == 1.0
    assert m["t2i_r1"] == 1.0


def test_4pillar_mix_summary_and_adapters() -> None:
    from deepkedi.data.embed_datamix import (
        extract_image_and_captions,
        format_qa_as_caption,
        summarize_embed_mix,
    )

    s = summarize_embed_mix("milestone2_400k")
    assert s["total_effective_train_rows"] == 400_000
    assert s["total_unique_images"] == 390_400
    assert s["domain_effective_mix"]["dense_web"]["pct"] == 45.0
    assert s["domain_effective_mix"]["human_photo"]["pct"] == 25.0
    assert s["domain_effective_mix"]["spatial_comp"]["pct"] == 15.0
    assert s["domain_effective_mix"]["ocr_doc"]["pct"] == 15.0

    # AI2D multiple-choice answer resolution into semantic option text
    q_ai2d = (
        "Question: What do respiration and combustion give out\n"
        "Choices:\nA. Oxygen\nB. Carbon dioxide\nC. Nitrogen\n"
        "Answer with the option's letter from the given choices directly."
    )
    assert format_qa_as_caption(q_ai2d, "B") == "What do respiration and combustion give out? Carbon dioxide"

    # ChartQA boilerplate stripping
    q_chart = "Is the value of Favorable 38 in 2015?\nShort answer required."
    assert format_qa_as_caption(q_chart, "Yes.") == "Is the value of Favorable 38 in 2015? Yes."

    # Adapter extraction checks
    _, caps_recap = extract_image_and_captions(
        {"image": b"fake", "conversations": [{"from": "human", "value": "<image>"}, {"from": "gpt", "value": "A red fox in snow."}]},
        "llava_recap",
    )
    assert caps_recap == ["A red fox in snow."]

    _, caps_coco = extract_image_and_captions(
        {"image": b"fake", "answer": ["Cap one.", "Cap two."]},
        "coco_answer",
    )
    assert caps_coco == ["Cap one.", "Cap two."]


def test_memmap_teacher_cache_upsampled_cache_idx_and_per_domain_eval(tmp_path: Path) -> None:
    from PIL import Image as PILImage
    from deepkedi.data.image_text import precompute_teacher_cache_memmap
    from deepkedi.eval.retrieval import evaluate_dual_encoder_retrieval

    # Create 6 real tiny JPEGs on disk with 3 domains
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    unique_recs = []
    domains = ["human_photo", "human_photo", "spatial_comp", "spatial_comp", "ocr_doc", "ocr_doc"]
    for i, dom in enumerate(domains):
        arr = np.full((64, 64, 3), fill_value=30 + i * 35, dtype=np.uint8)
        rel = f"images/{i:03d}.jpg"
        PILImage.fromarray(arr).save(tmp_path / rel, format="JPEG")
        unique_recs.append(
            {
                "image": rel,
                "caption": f"sample {dom} scene number {i}",
                "captions": [f"sample {dom} scene number {i}", f"alt caption {i}"],
                "domain": dom,
                "cache_idx": i,
            }
        )

    unique_manifest = tmp_path / "unique_train_manifest.jsonl"
    unique_manifest.write_text("\n".join(json.dumps(r) for r in unique_recs) + "\n", encoding="utf-8")

    # Upsample spatial_comp rows 2x in train_manifest while keeping original cache_idx!
    train_recs = list(unique_recs) + [unique_recs[2], unique_recs[3]]
    train_manifest = tmp_path / "train_manifest.jsonl"
    train_manifest.write_text("\n".join(json.dumps(r) for r in train_recs) + "\n", encoding="utf-8")

    # Mock frozen teacher with dim=1152 (matching SigLIP-2 So400m!)
    class _MockTeacher:
        model_name = "mock/siglip2-so400m"
        embed_dim = 1152

        def encode(self, raw_rgbs, captions):
            b = len(raw_rgbs)
            gen = torch.Generator().manual_seed(b + len(captions[0]))
            return torch.randn(b, self.embed_dim, generator=gen), torch.randn(b, self.embed_dim, generator=gen)

    cache_dir = tmp_path / "teacher_cache"
    precompute_teacher_cache_memmap(
        manifest_path=unique_manifest,
        teacher=_MockTeacher(),  # type: ignore[arg-type]
        cache_dir=cache_dir,
        image_root=tmp_path,
        batch_size=3,
        flush_every=3,
        verbose=False,
    )
    assert (cache_dir / "image_embeds.npy").exists()
    assert (cache_dir / "text_embeds.npy").exists()

    # Load upsampled train manifest against 6-row memmap teacher cache
    tf = ImagePreprocessor(image_size=64, train=False)
    ds = LocalManifestImageTextDataset(
        manifest_path=train_manifest,
        image_root=tmp_path,
        transform=tf,
        teacher_cache_path=cache_dir,
    )
    assert len(ds) == 8
    assert ds.teacher_embed_dim == 1152
    # Upsampled row 6 (cache_idx=2) must match original row 2's teacher vector exactly!
    assert torch.allclose(ds[6]["teacher_image_embed"], ds[2]["teacher_image_embed"])

    # Run per-domain retrieval eval + GradCache distillation training with memmap cache
    tok = _SimpleWordTokenizer(vocab_size=128)
    cfg = build_embed_config("tiny", vocab_size=tok.vocab_size, image_size=64, max_text_len=24)
    model = DeepKediDualEncoder(cfg)
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=ImageTextCollator(tok, max_text_len=24))

    tcfg = EmbedTrainConfig(
        output_dir=str(tmp_path / "run_memmap"),
        micro_batch_size=4,
        effective_batch_size=8,
        use_grad_cache=True,
        max_steps=2,
        distill_weight=1.0,
        dtype="fp32",
        log_interval=1,
        eval_interval=2,
        save_interval=2,
    )
    summary = run_embed_training(
        model=model,
        train_loader=loader,
        cfg=tcfg,
        device=DEVICE,
        val_loader=loader,
        teacher_embed_dim=ds.teacher_embed_dim,
        verbose=False,
    )
    assert summary["steps_completed"] == 2
    assert "by_domain" in summary["final_val"]
    assert set(summary["final_val"]["by_domain"].keys()) == {"human_photo", "ocr_doc", "spatial_comp"}


def test_zero_shot_and_knn_probe_helpers() -> None:
    from deepkedi.eval.retrieval import evaluate_knn_probe, evaluate_zero_shot_classification

    # Synthetic separable embeddings for k-NN probe (must hit 100%)
    tr_emb = torch.tensor([[1.0, 0.0], [0.98, 0.1], [0.0, 1.0], [0.1, 0.98]])
    tr_y = [0, 0, 1, 1]
    te_emb = torch.tensor([[0.99, 0.05], [0.05, 0.99]])
    te_y = [0, 1]
    knn = evaluate_knn_probe(tr_emb, tr_y, te_emb, te_y, k=2)
    assert knn["knn_top1"] == 1.0

    # Smoke test zero-shot helper with tiny CPU embedder
    tok = _SimpleWordTokenizer(vocab_size=128)
    cfg = build_embed_config("tiny", vocab_size=tok.vocab_size, image_size=64, max_text_len=16)
    model = DeepKediDualEncoder(cfg)
    embedder = DeepKediEmbedder(model, tok, device="cpu", dtype_name="fp32")  # type: ignore[arg-type]
    imgs = [np.zeros((64, 64, 3), dtype=np.uint8), np.full((64, 64, 3), 255, dtype=np.uint8)]
    zs = evaluate_zero_shot_classification(
        embedder, imgs, [0, 1], ["cat", "dog"], templates=("a photo of a {}.",), batch_size=2
    )
    assert zs["n_samples"] == 2.0
    assert zs["n_classes"] == 2.0
    assert 0.0 <= zs["top1"] <= 1.0


def test_sharded_binary_pack_dataset_and_highres_summary(tmp_path: Path) -> None:
    import io
    import json
    import pickle
    from PIL import Image
    from deepkedi.data.embed_datamix import summarize_embed_mix
    from deepkedi.data.image_text import LocalManifestImageTextDataset

    # 1. Verify highres_100k preset summary
    s = summarize_embed_mix("highres_100k")
    assert s["total_unique_images"] == 99_000
    assert s["total_effective_train_rows"] == 108_600
    assert s["default_image_max_side"] == 1024
    assert s["default_storage_format"] == "pack"
    assert s["domain_effective_mix"]["ocr_doc"]["pct"] > 40.0

    # 2. Build a real concatenated binary JPEG pack & verify O(1) random access + pickle safety
    pack_rel = "packs/demo_000.bin"
    pack_abs = tmp_path / pack_rel
    pack_abs.parent.mkdir(parents=True, exist_ok=True)

    colors = [(220, 20, 20), (20, 220, 20), (20, 20, 220)]
    records = []
    offset = 0
    with pack_abs.open("wb") as fh:
        for i, col in enumerate(colors):
            im = Image.new("RGB", (64, 64), color=col)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=95)
            jb = buf.getvalue()
            fh.write(jb)
            records.append(
                {
                    "pack": [pack_rel, offset, len(jb)],
                    "caption": f"color block {i}",
                    "domain": "ocr_doc",
                    "cache_idx": i,
                }
            )
            offset += len(jb)

    manifest = tmp_path / "train_manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    ds = LocalManifestImageTextDataset(manifest_path=manifest, image_root=tmp_path, return_raw=True)
    # Prime handle then verify pickling (simulates Windows DataLoader spawn worker)
    _ = ds[0]
    ds_unpickled = pickle.loads(pickle.dumps(ds))
    for i, col in enumerate(colors):
        row = ds_unpickled[i]
        rgb = row["raw_rgb"]
        assert rgb.shape == (64, 64, 3)
        mean_rgb = rgb.mean(axis=(0, 1))
        # Dominant RGB channel must match the packed image color
        assert int(np.argmax(mean_rgb)) == i
        assert row["caption"] == f"color block {i}"
    ds._pack_reader.close()
    ds_unpickled._pack_reader.close()


def test_phase15_highres_adaptation_preserves_logits(tmp_path: Path) -> None:
    from safetensors.torch import load_file as load_safetensors
    from deepkedi.models.embeddings import save_embed_checkpoint

    tok = _SimpleWordTokenizer(vocab_size=128)
    cfg_lo = build_embed_config("tiny", vocab_size=tok.vocab_size, image_size=64, max_text_len=16)
    model_lo = DeepKediDualEncoder(cfg_lo)
    with torch.no_grad():
        model_lo.logit_scale.fill_(3.2)
        model_lo.logit_bias.fill_(-7.5)
    ckpt_lo = save_embed_checkpoint(model_lo, tmp_path / "ckpt_64")

    # Adapt weights into a 128x128 model via dynamic 2D-RoPE with auto_init_logit_bias=False
    cfg_hi = build_embed_config("tiny", vocab_size=tok.vocab_size, image_size=128, max_text_len=16)
    model_hi = DeepKediDualEncoder(cfg_hi)
    model_hi.load_state_dict(load_safetensors(str(ckpt_lo / "model.safetensors")), strict=True)

    tf = ImagePreprocessor(image_size=128, train=False)
    ds = SyntheticImageTextDataset(num_samples=16, image_size=128, seed=7, transform=tf)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=ImageTextCollator(tok, max_text_len=16))

    tcfg = EmbedTrainConfig(
        run_name="test-highres-adapt",
        output_dir=str(tmp_path / "run_128"),
        micro_batch_size=8,
        effective_batch_size=8,
        use_grad_cache=False,
        auto_init_logit_bias=False,
        max_steps=2,
        learning_rate=1e-4,
        dtype="fp32",
        grad_checkpointing=True,
        log_interval=1,
        eval_interval=2,
        save_interval=2,
    )
    summary = run_embed_training(
        model=model_hi,
        train_loader=loader,
        cfg=tcfg,
        device=torch.device("cpu"),
        verbose=False,
    )
    assert summary["steps_completed"] == 2
    # Logit bias should remain near pretrained -7.5 (not reset to -log(7) ~= -1.95!)
    assert model_hi.logit_bias.item() < -6.0


def test_procrustes_teacher_proj_alignment() -> None:
    import torch.nn as nn
    from deepkedi.train.embed_trainer import align_teacher_projection_procrustes

    torch.manual_seed(123)
    tok = _SimpleWordTokenizer(vocab_size=128)
    cfg = build_embed_config("tiny", vocab_size=tok.vocab_size, image_size=64, max_text_len=16)
    model = DeepKediDualEncoder(cfg).eval()
    d_s, d_t = cfg.embed_dim, 256

    # Ground-truth orthogonal map R: d_s -> d_t (shape [d_t, d_s])
    r_true = torch.empty(d_t, d_s)
    nn.init.orthogonal_(r_true)

    tf = ImagePreprocessor(image_size=64, train=False)
    ds = SyntheticImageTextDataset(num_samples=64, image_size=64, seed=5, transform=tf)
    collator = ImageTextCollator(tok, max_text_len=16)

    # Build a synthetic batch list whose teacher embeddings are exactly R_true @ student
    batches = []
    for start in range(0, 64, 16):
        b = collator([ds[i] for i in range(start, start + 16)])
        with torch.no_grad():
            si = model.encode_image(b["pixel_values"], normalize=True)
            st = model.encode_text(b["input_ids"], attention_mask=b["attention_mask"], normalize=True)
            b["teacher_image_embeds"] = si @ r_true.T
            b["teacher_text_embeds"] = st @ r_true.T
        batches.append(b)

    # Random mismatched projection -> Procrustes should jump cos from ~0 to > 0.999
    proj = nn.Linear(d_s, d_t, bias=False)
    nn.init.orthogonal_(proj.weight)
    info = align_teacher_projection_procrustes(
        model=model,
        teacher_proj=proj,
        train_loader=batches,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        dtype_name="fp32",
        max_batches=4,
    )
    assert info["n_vecs"] == 128.0
    assert abs(info["cos_before"]) < 0.25
    assert info["cos_after"] > 0.999




