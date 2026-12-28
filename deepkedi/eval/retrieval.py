"""Image/Text retrieval evaluation, zero-shot classification, and standalone Embedder API."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from deepkedi.data.image_text import ImagePreprocessor, ImageTextCollator
from deepkedi.models.embeddings import (
    DeepKediDualEncoder,
    load_embed_checkpoint,
)
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.rocm_utils import get_autocast_ctx, get_device


def compute_retrieval_metrics(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    captions: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute exact I2T and T2I Recall@1/5/10, Median Rank, and cosine separation.

    If ``captions`` is provided, duplicate caption strings are treated as valid
    positive matches so synthetic or multi-caption benchmarks are scored fairly.
    """
    img = F.normalize(image_embeds.detach().float().cpu(), p=2, dim=-1)
    txt = F.normalize(text_embeds.detach().float().cpu(), p=2, dim=-1)
    n = img.size(0)
    if n == 0:
        return {}

    sim = img @ txt.T  # [N, N]
    pos_mask = torch.eye(n, dtype=torch.bool)
    if captions is not None and len(captions) == n:
        for i in range(n):
            ci = captions[i]
            for j in range(i + 1, n):
                if ci == captions[j]:
                    pos_mask[i, j] = True
                    pos_mask[j, i] = True

    def _direction_stats(scores: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
        # scores: [N, N], higher is better; mask[i, j] True if j is a valid match for i
        order = torch.argsort(scores, dim=-1, descending=True)
        ranks: list[int] = []
        for i in range(n):
            row_matches = mask[i][order[i]]
            best_rank = int(torch.nonzero(row_matches, as_tuple=False)[0].item()) + 1
            ranks.append(best_rank)
        ranks_t = torch.tensor(ranks, dtype=torch.float32)
        return {
            "r1": float((ranks_t <= 1).float().mean().item()),
            "r5": float((ranks_t <= min(5, n)).float().mean().item()),
            "r10": float((ranks_t <= min(10, n)).float().mean().item()),
            "medr": float(ranks_t.median().item()),
            "meanr": float(ranks_t.mean().item()),
        }

    i2t = _direction_stats(sim, pos_mask)
    t2i = _direction_stats(sim.T, pos_mask.T)

    pos_vals = sim[pos_mask]
    neg_vals = sim[~pos_mask]
    pos_mean = float(pos_vals.mean().item()) if pos_vals.numel() > 0 else 0.0
    neg_mean = float(neg_vals.mean().item()) if neg_vals.numel() > 0 else 0.0

    return {
        "n_pairs": float(n),
        "i2t_r1": round(i2t["r1"], 4),
        "i2t_r5": round(i2t["r5"], 4),
        "i2t_r10": round(i2t["r10"], 4),
        "i2t_medr": round(i2t["medr"], 2),
        "t2i_r1": round(t2i["r1"], 4),
        "t2i_r5": round(t2i["r5"], 4),
        "t2i_r10": round(t2i["r10"], 4),
        "t2i_medr": round(t2i["medr"], 2),
        "mean_r1": round(0.5 * (i2t["r1"] + t2i["r1"]), 4),
        "pos_cos": round(pos_mean, 4),
        "neg_cos": round(neg_mean, 4),
        "cos_gap": round(pos_mean - neg_mean, 4),
    }


@torch.no_grad()
def evaluate_dual_encoder_retrieval(
    model: DeepKediDualEncoder,
    dataloader: DataLoader,
    device: torch.device,
    dtype_name: str = "bf16",
    max_samples: int | None = None,
    eval_mrl: bool = True,
) -> dict[str, Any]:
    """Run full-dataset I2T/T2I retrieval evaluation (including optional MRL prefix sweep)."""
    was_training = model.training
    model.eval()

    img_chunks: list[torch.Tensor] = []
    txt_chunks: list[torch.Tensor] = []
    captions: list[str] = []
    domains: list[str] = []
    seen = 0

    for batch in dataloader:
        pv = batch["pixel_values"].to(device, non_blocking=True)
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with get_autocast_ctx(dtype_name, device):
            ie = model.encode_image(pv, normalize=True)
            te = model.encode_text(ids, attention_mask=mask, normalize=True)
        img_chunks.append(ie.float().cpu())
        txt_chunks.append(te.float().cpu())
        captions.extend(batch.get("captions", []))
        domains.extend(batch.get("domains", ["default"] * pv.size(0)))
        seen += pv.size(0)
        if max_samples is not None and seen >= max_samples:
            break

    if was_training:
        model.train()

    if not img_chunks:
        return {}

    all_img = torch.cat(img_chunks, dim=0)
    all_txt = torch.cat(txt_chunks, dim=0)
    if max_samples is not None:
        all_img = all_img[:max_samples]
        all_txt = all_txt[:max_samples]
        captions = captions[:max_samples]
        domains = domains[:max_samples]

    caps_arg = captions if len(captions) == all_img.size(0) else None
    metrics: dict[str, Any] = compute_retrieval_metrics(all_img, all_txt, captions=caps_arg)

    # Per-domain breakdown (e.g., COCO photography vs DOCCI spatial vs TextCaps OCR)
    unique_domains = sorted(set(domains))
    if len(unique_domains) > 1 and len(domains) == all_img.size(0):
        by_domain: dict[str, dict[str, float]] = {}
        for dom in unique_domains:
            idxs = [i for i, d in enumerate(domains) if d == dom]
            if len(idxs) >= 2:
                idx_t = torch.tensor(idxs, dtype=torch.long)
                dom_caps = [captions[i] for i in idxs] if caps_arg is not None else None
                dm = compute_retrieval_metrics(all_img[idx_t], all_txt[idx_t], captions=dom_caps)
                by_domain[dom] = {
                    "n_pairs": dm["n_pairs"],
                    "i2t_r1": dm["i2t_r1"],
                    "t2i_r1": dm["t2i_r1"],
                    "mean_r1": dm["mean_r1"],
                    "i2t_r5": dm["i2t_r5"],
                    "t2i_r5": dm["t2i_r5"],
                    "cos_gap": dm["cos_gap"],
                }
        if by_domain:
            metrics["by_domain"] = by_domain

    if eval_mrl and model.cfg.mrl_dims:
        mrl_scores: dict[str, dict[str, float]] = {}
        for d in model.cfg.mrl_dims:
            if 0 < d <= all_img.size(-1):
                sub = compute_retrieval_metrics(all_img[:, :d], all_txt[:, :d], captions=caps_arg)
                mrl_scores[str(d)] = {
                    "i2t_r1": sub["i2t_r1"],
                    "t2i_r1": sub["t2i_r1"],
                    "mean_r1": sub["mean_r1"],
                    "cos_gap": sub["cos_gap"],
                }
        metrics["mrl"] = mrl_scores

    return metrics


DEFAULT_ZERO_SHOT_TEMPLATES: tuple[str, ...] = (
    "a photo of a {}.",
    "a photo of the {}.",
    "an image of a {}.",
    "a close-up photo of a {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a bright photo of a {}.",
    "a cropped photo of a {}.",
)


@torch.no_grad()
def evaluate_zero_shot_classification(
    embedder: "DeepKediEmbedder",
    images: Sequence[Any],
    labels: Sequence[int],
    class_names: Sequence[str],
    templates: Sequence[str] = DEFAULT_ZERO_SHOT_TEMPLATES,
    batch_size: int = 64,
    dim: int | None = None,
) -> dict[str, float]:
    """Compute CLIP/SigLIP-style prompt-ensembled zero-shot Top-1 and Top-5 accuracy."""
    if not images:
        return {}
    num_classes = len(class_names)
    clean_names = [c.replace("_", " ").strip() for c in class_names]

    # Build L2-normalized class prototype matrix [C, D] averaged across prompt templates
    prompts: list[str] = []
    for name in clean_names:
        for tmpl in templates:
            prompts.append(tmpl.format(name))
    all_txt = embedder.encode_texts(prompts, batch_size=max(64, batch_size), dim=dim, normalize=True)
    n_t = len(templates)
    proto = all_txt.view(num_classes, n_t, -1).mean(dim=1)
    proto = F.normalize(proto.float(), p=2, dim=-1)  # [C, D]

    img_vecs = embedder.encode_images(images, batch_size=batch_size, dim=dim, normalize=True).float()
    logits = img_vecs @ proto.T  # [N, C]
    target = torch.tensor(labels, dtype=torch.long)

    top1 = (logits.argmax(dim=-1) == target).float().mean().item()
    k5 = min(5, num_classes)
    top5_idx = logits.topk(k5, dim=-1).indices
    top5 = (top5_idx == target.unsqueeze(-1)).any(dim=-1).float().mean().item()

    return {
        "n_samples": float(len(labels)),
        "n_classes": float(num_classes),
        "top1": round(float(top1), 4),
        "top5": round(float(top5), 4),
    }


@torch.no_grad()
def evaluate_knn_probe(
    train_embeds: torch.Tensor,
    train_labels: Sequence[int],
    test_embeds: torch.Tensor,
    test_labels: Sequence[int],
    k: int = 20,
    temperature: float = 0.07,
) -> dict[str, float]:
    """Weighted cosine k-NN probe (DINOv2/SigLIP style) to measure raw vision feature quality."""
    tr = F.normalize(train_embeds.detach().float().cpu(), p=2, dim=-1)
    te = F.normalize(test_embeds.detach().float().cpu(), p=2, dim=-1)
    tr_y = torch.tensor(train_labels, dtype=torch.long)
    te_y = torch.tensor(test_labels, dtype=torch.long)
    num_classes = int(max(tr_y.max().item(), te_y.max().item())) + 1
    k_eff = min(k, tr.size(0))

    sim = te @ tr.T  # [N_test, N_train]
    vals, idxs = sim.topk(k_eff, dim=-1)
    weights = (vals / max(temperature, 1e-4)).exp()
    neighbor_labels = tr_y[idxs]  # [N_test, k]

    votes = torch.zeros(te.size(0), num_classes, dtype=torch.float32)
    votes.scatter_add_(1, neighbor_labels, weights)
    top1 = (votes.argmax(dim=-1) == te_y).float().mean().item()
    return {
        "n_train": float(tr.size(0)),
        "n_test": float(te.size(0)),
        "k": float(k_eff),
        "knn_top1": round(float(top1), 4),
    }


class DeepKediEmbedder:
    """Ergonomic standalone inference API for DeepKedi Image/Text embeddings & VLM features.

    Example:
        embedder = DeepKediEmbedder.from_pretrained("checkpoints/embed_small", "checkpoints/tokenizer")
        img_vecs = embedder.encode_images(["cat.jpg", "dog.jpg"], dim=256)
        txt_vecs = embedder.encode_texts(["a photo of a cat", "a photo of a dog"], dim=256)
        scores = img_vecs @ txt_vecs.T
        vlm_tokens, grid = embedder.extract_vlm_features(["cat.jpg"])
    """

    def __init__(
        self,
        model: DeepKediDualEncoder,
        tokenizer: DeepKediTokenizer,
        device: torch.device | str | None = None,
        dtype_name: str = "bf16",
    ) -> None:
        self.device = torch.device(device) if device is not None else get_device()
        self.dtype_name = dtype_name
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.preprocess = ImagePreprocessor(
            image_size=model.cfg.vision.image_size,
            mean=model.cfg.image_mean,
            std=model.cfg.image_std,
            train=False,
        )
        self.collator = ImageTextCollator(
            tokenizer=tokenizer,
            max_text_len=model.cfg.text.max_seq_len,
            pad_to_multiple=8,
        )

    @classmethod
    def from_pretrained(
        cls,
        ckpt_dir: str | Path,
        tokenizer_dir: str | Path | None = None,
        device: torch.device | str | None = None,
        dtype_name: str = "bf16",
    ) -> "DeepKediEmbedder":
        ckpt_dir = Path(ckpt_dir)
        model = load_embed_checkpoint(ckpt_dir, device="cpu")
        tok_path = Path(tokenizer_dir) if tokenizer_dir is not None else ckpt_dir / "tokenizer"
        if not tok_path.exists():
            tok_path = ckpt_dir
        tokenizer = DeepKediTokenizer.from_pretrained(tok_path)
        return cls(model=model, tokenizer=tokenizer, device=device, dtype_name=dtype_name)

    @torch.no_grad()
    def encode_images(
        self,
        images: Sequence[Any],
        batch_size: int = 32,
        dim: int | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        out_chunks: list[torch.Tensor] = []
        for start in range(0, len(images), batch_size):
            batch_imgs = [self.preprocess(im) for im in images[start : start + batch_size]]
            pv = torch.stack(batch_imgs, dim=0).to(self.device)
            with get_autocast_ctx(self.dtype_name, self.device):
                emb = self.model.encode_image(pv, dim=dim, normalize=normalize)
            out_chunks.append(emb.float().cpu())
        return torch.cat(out_chunks, dim=0)

    @torch.no_grad()
    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        dim: int | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        out_chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start : start + batch_size])
            ids, mask = self.collator._encode_texts(chunk)
            ids = ids.to(self.device)
            mask = mask.to(self.device)
            with get_autocast_ctx(self.dtype_name, self.device):
                emb = self.model.encode_text(ids, attention_mask=mask, dim=dim, normalize=normalize)
            out_chunks.append(emb.float().cpu())
        return torch.cat(out_chunks, dim=0)

    @torch.no_grad()
    def similarity(
        self,
        images: Sequence[Any],
        texts: Sequence[str],
        dim: int | None = None,
        apply_siglip_sigmoid: bool = False,
    ) -> torch.Tensor:
        ie = self.encode_images(images, dim=dim, normalize=True)
        te = self.encode_texts(texts, dim=dim, normalize=True)
        cos = ie @ te.T
        if not apply_siglip_sigmoid:
            return cos
        scale = self.model.logit_scale.detach().float().cpu().clamp(max=self.model.cfg.max_logit_scale).exp()
        bias = self.model.logit_bias.detach().float().cpu()
        return torch.sigmoid(cos * scale + bias)

    @torch.no_grad()
    def extract_vlm_features(
        self,
        images: Sequence[Any],
        layer_idx: int | None = None,
        pixel_shuffle: int | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract Phase-2 VLM spatial visual tokens ``[B, N_vlm, D_vlm]`` & ``(gh, gw)``."""
        pv = torch.stack([self.preprocess(im) for im in images], dim=0).to(self.device)
        with get_autocast_ctx(self.dtype_name, self.device):
            feats, grid = self.model.vision.get_vlm_features(
                pv, layer_idx=layer_idx, pixel_shuffle=pixel_shuffle
            )
        return feats.float().cpu(), grid
