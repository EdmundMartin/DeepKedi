"""4-Pillar Frontier Multimodal Dataset Mixer for DeepKedi Image/Text Embeddings.

Builds a curated, balanced, SSD-cached local dataset from verified embedded-image
HuggingFace Parquet & WebDataset repositories (zero dead-URL scraping) spanning
four complementary visual-language pillars:

  1. ``dense_web``    (~45%): LLaVA-ReCap-558K + CC3M-WDS (broad open-vocab + dense descriptions)
  2. ``human_photo``  (~25%): COCO-Caption + Flickr30k + Localized Narratives (multi-caption photography)
  3. ``spatial_comp`` (~15%): DOCCI (2x upsampled) + Localized Narratives (fine-grained spatial/color/layout)
  4. ``ocr_doc``      (~15%): TextCaps + ChartQA + DocVQA + OCR-VQA + AI2D (scene text, charts, documents, diagrams)

Plus a 3-domain held-out validation suite (COCO-2017 Val, DOCCI Test, TextCaps Val)
so retrieval R@1/R@5 can be tracked separately across General Photography, Spatial
Composition, and OCR.

Storage is Windows/NTFS-friendly (2-level JPEG subdirectories of 1,000 files each),
per-source resumable (Ctrl+C safe), and assigns a deterministic ``cache_idx`` to
every unique image-caption pair so offline SigLIP-2 teacher caching embeds each
unique pair exactly once even when sources like DOCCI are upsampled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Literal

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover
    PILImage = None  # type: ignore[assignment]


DomainName = Literal["dense_web", "human_photo", "spatial_comp", "ocr_doc"]
AdapterName = Literal[
    "llava_recap",
    "wds_jpg_txt",
    "coco_answer",
    "flickr_caption",
    "docci_text",
    "cauldron_caption",
    "cauldron_qa",
]


@dataclass(frozen=True)
class EmbedSourceSpec:
    """Specification for a single HuggingFace image-text source in the 4-pillar mix."""

    name: str
    domain: DomainName
    hf_repo: str
    hf_config: str | None
    split: str
    adapter: AdapterName
    target_samples: int
    skip_samples: int = 0
    upsample: int = 1


# ----------------------------------------------------------------------
# Mix Presets: Quick (20K), Milestone 1 (100K), Milestone 2 (400K)
# ----------------------------------------------------------------------


MILESTONE2_400K_SOURCES: list[EmbedSourceSpec] = [
    # Pillar 1: Dense Recaptioned Web (~45% = 180,000)
    EmbedSourceSpec(
        name="llava_recap_558k",
        domain="dense_web",
        hf_repo="lmms-lab/LLaVA-ReCap-558K",
        hf_config=None,
        split="train",
        adapter="llava_recap",
        target_samples=130_000,
    ),
    EmbedSourceSpec(
        name="cc3m_wds",
        domain="dense_web",
        hf_repo="pixparse/cc3m-wds",
        hf_config=None,
        split="train",
        adapter="wds_jpg_txt",
        target_samples=50_000,
    ),
    # Pillar 2: Clean Human Multi-Caption Photography (~25% = 100,000)
    EmbedSourceSpec(
        name="coco_caption",
        domain="human_photo",
        hf_repo="lmms-lab/COCO-Caption",
        hf_config=None,
        split="val",
        adapter="coco_answer",
        target_samples=40_000,
    ),
    EmbedSourceSpec(
        name="flickr30k",
        domain="human_photo",
        hf_repo="lmms-lab/flickr30k",
        hf_config=None,
        split="test",
        adapter="flickr_caption",
        target_samples=30_000,
    ),
    EmbedSourceSpec(
        name="localized_narratives_photo",
        domain="human_photo",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="localized_narratives",
        split="train",
        adapter="cauldron_caption",
        target_samples=30_000,
        skip_samples=0,
    ),
    # Pillar 3: Fine-Grained Spatial & Compositional (~15% = 60,000 effective)
    EmbedSourceSpec(
        name="docci_train",
        domain="spatial_comp",
        hf_repo="AKCIT/docci",
        hf_config=None,
        split="train",
        adapter="docci_text",
        target_samples=9_600,
        upsample=2,  # 19,200 effective rows, stored & teacher-cached once
    ),
    EmbedSourceSpec(
        name="localized_narratives_spatial",
        domain="spatial_comp",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="localized_narratives",
        split="train",
        adapter="cauldron_caption",
        target_samples=40_800,
        skip_samples=30_000,
    ),
    # Pillar 4: OCR, Scene Text, Charts, Documents & Diagrams (~15% = 60,000)
    EmbedSourceSpec(
        name="textcaps_train",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="textcaps",
        split="train",
        adapter="cauldron_caption",
        target_samples=21_000,
        skip_samples=0,
    ),
    EmbedSourceSpec(
        name="chartqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="chartqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=15_000,
    ),
    EmbedSourceSpec(
        name="docvqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="docvqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=9_000,
    ),
    EmbedSourceSpec(
        name="ocrvqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="ocrvqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=12_000,
    ),
    EmbedSourceSpec(
        name="ai2d",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="ai2d",
        split="train",
        adapter="cauldron_qa",
        target_samples=3_000,
    ),
]


def _scale_sources(
    base_sources: list[EmbedSourceSpec],
    scale: float,
    caps: dict[str, int] | None = None,
) -> list[EmbedSourceSpec]:
    out: list[EmbedSourceSpec] = []
    for s in base_sources:
        n = max(1, int(round(s.target_samples * scale)))
        if caps and s.name in caps:
            n = min(n, caps[s.name])
        out.append(
            EmbedSourceSpec(
                name=s.name,
                domain=s.domain,
                hf_repo=s.hf_repo,
                hf_config=s.hf_config,
                split=s.split,
                adapter=s.adapter,
                target_samples=n,
                skip_samples=s.skip_samples,
                upsample=s.upsample,
            )
        )
    return out


MILESTONE1_100K_SOURCES: list[EmbedSourceSpec] = _scale_sources(
    MILESTONE2_400K_SOURCES,
    scale=0.25,
    caps={"docci_train": 6_000},
)

QUICK_20K_SOURCES: list[EmbedSourceSpec] = _scale_sources(
    MILESTONE2_400K_SOURCES,
    scale=0.05,
)

# Phase 1.5 High-Resolution (512x512) Adaptation Mix (~99K unique -> ~108.6K effective):
# Heavily skewed toward native high-res OCR, documents, charts, diagrams (~45.5%),
# high-res spatial photos like DOCCI 1536x2048 (~31.5%), and clean general photos (~23%).
HIGHRES_100K_SOURCES: list[EmbedSourceSpec] = [
    # Pillar 4 (Priority): OCR, Documents, Charts & Diagrams (~45.5% = 49,400)
    EmbedSourceSpec(
        name="docvqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="docvqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=9_000,
    ),
    EmbedSourceSpec(
        name="chartqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="chartqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=15_000,
    ),
    EmbedSourceSpec(
        name="textcaps_train",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="textcaps",
        split="train",
        adapter="cauldron_caption",
        target_samples=15_000,
        skip_samples=0,
    ),
    EmbedSourceSpec(
        name="ocrvqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="ocrvqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=8_000,
    ),
    EmbedSourceSpec(
        name="ai2d",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="ai2d",
        split="train",
        adapter="cauldron_qa",
        target_samples=2_400,
    ),
    # Pillar 3: High-Res Spatial & Compositional (~31.5% = 34,200 effective)
    EmbedSourceSpec(
        name="docci_train",
        domain="spatial_comp",
        hf_repo="AKCIT/docci",
        hf_config=None,
        split="train",
        adapter="docci_text",
        target_samples=9_600,
        upsample=2,  # 19,200 effective rows, stored once
    ),
    EmbedSourceSpec(
        name="localized_narratives_spatial",
        domain="spatial_comp",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="localized_narratives",
        split="train",
        adapter="cauldron_caption",
        target_samples=15_000,
        skip_samples=30_000,
    ),
    # Pillars 1 & 2: Clean Photography & Dense Captions (~23.0% = 25,000)
    EmbedSourceSpec(
        name="coco_caption",
        domain="human_photo",
        hf_repo="lmms-lab/COCO-Caption",
        hf_config=None,
        split="val",
        adapter="coco_answer",
        target_samples=12_000,
    ),
    EmbedSourceSpec(
        name="flickr30k",
        domain="human_photo",
        hf_repo="lmms-lab/flickr30k",
        hf_config=None,
        split="test",
        adapter="flickr_caption",
        target_samples=8_000,
    ),
    EmbedSourceSpec(
        name="llava_recap_558k",
        domain="dense_web",
        hf_repo="lmms-lab/LLaVA-ReCap-558K",
        hf_config=None,
        split="train",
        adapter="llava_recap",
        target_samples=5_000,
    ),
]

# Stage A Scale-Up Mix (~950K unique -> ~959.6K effective; >90% brand-new unseen images!):
# Continues from DeepKedi-Embed-Base-161M (400K) using skip_samples past every prior slice,
# pairing 861K fresh open-vocab web/recap/narrative/OCR images with ~98K high-signal replay
# anchors (DOCCI, COCO, Flickr30k, DocVQA, ChartQA, TextCaps) to prevent forgetting.
SCALE_1M_SOURCES: list[EmbedSourceSpec] = [
    # Pillar 1: Fresh Dense Recaptions & Open-Vocab Web (~73.0% = 700,000 — 100% fresh!)
    EmbedSourceSpec(
        name="cc3m_wds_scale",
        domain="dense_web",
        hf_repo="pixparse/cc3m-wds",
        hf_config=None,
        split="train",
        adapter="wds_jpg_txt",
        target_samples=380_000,
        skip_samples=50_000,
    ),
    EmbedSourceSpec(
        name="llava_recap_scale",
        domain="dense_web",
        hf_repo="lmms-lab/LLaVA-ReCap-558K",
        hf_config=None,
        split="train",
        adapter="llava_recap",
        target_samples=320_000,
        skip_samples=130_000,
    ),
    # Pillar 3: Fresh Spatial Narratives + DOCCI Replay (~12.4% = 119,200 effective)
    EmbedSourceSpec(
        name="localized_narratives_scale",
        domain="spatial_comp",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="localized_narratives",
        split="train",
        adapter="cauldron_caption",
        target_samples=100_000,
        skip_samples=70_800,
    ),
    EmbedSourceSpec(
        name="docci_train",
        domain="spatial_comp",
        hf_repo="AKCIT/docci",
        hf_config=None,
        split="train",
        adapter="docci_text",
        target_samples=9_600,
        upsample=2,
    ),
    # Pillar 2: Human Multi-Caption Photography Replay (~4.7% = 45,000)
    EmbedSourceSpec(
        name="coco_caption",
        domain="human_photo",
        hf_repo="lmms-lab/COCO-Caption",
        hf_config=None,
        split="val",
        adapter="coco_answer",
        target_samples=25_000,
    ),
    EmbedSourceSpec(
        name="flickr30k",
        domain="human_photo",
        hf_repo="lmms-lab/flickr30k",
        hf_config=None,
        split="test",
        adapter="flickr_caption",
        target_samples=20_000,
    ),
    # Pillar 4: Fresh Scene-Text/Chart QA + OCR Replay (~9.9% = 95,400)
    EmbedSourceSpec(
        name="textvqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="textvqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=20_000,
    ),
    EmbedSourceSpec(
        name="st_vqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="st_vqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=16_000,
    ),
    EmbedSourceSpec(
        name="plotqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="plotqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=15_000,
    ),
    EmbedSourceSpec(
        name="dvqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="dvqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=10_000,
    ),
    EmbedSourceSpec(
        name="textcaps_train",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="textcaps",
        split="train",
        adapter="cauldron_caption",
        target_samples=15_000,
        skip_samples=0,
    ),
    EmbedSourceSpec(
        name="chartqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="chartqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=10_400,
    ),
    EmbedSourceSpec(
        name="docvqa",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="docvqa",
        split="train",
        adapter="cauldron_qa",
        target_samples=9_000,
    ),
]

VAL_4PILLAR_SOURCES: list[EmbedSourceSpec] = [
    EmbedSourceSpec(
        name="val_coco2017",
        domain="human_photo",
        hf_repo="lmms-lab-encoder/COCO-Caption2017",
        hf_config=None,
        split="val",
        adapter="coco_answer",
        target_samples=500,
    ),
    EmbedSourceSpec(
        name="val_docci_test",
        domain="spatial_comp",
        hf_repo="AKCIT/docci",
        hf_config=None,
        split="test",
        adapter="docci_text",
        target_samples=500,
    ),
    EmbedSourceSpec(
        name="val_textcaps",
        domain="ocr_doc",
        hf_repo="HuggingFaceM4/the_cauldron",
        hf_config="textcaps",
        split="train",
        adapter="cauldron_caption",
        target_samples=500,
        skip_samples=21_000,
    ),
]

EMBED_MIX_PRESETS: dict[str, list[EmbedSourceSpec]] = {
    "quick_20k": QUICK_20K_SOURCES,
    "milestone1_100k": MILESTONE1_100K_SOURCES,
    "milestone2_400k": MILESTONE2_400K_SOURCES,
    "highres_100k": HIGHRES_100K_SOURCES,
    "scale_1m": SCALE_1M_SOURCES,
}


# ----------------------------------------------------------------------
# Text Cleaning & Per-Adapter Extraction Helpers
# ----------------------------------------------------------------------


_BOILERPLATE_LINES_RE = re.compile(
    r"(?im)^(?:"
    r"short answer required\.?|"
    r"offer a terse response\.?|"
    r"make the answer very short\.?|"
    r"answer the question using a single word or phrase\.?|"
    r"answer concisely\.?|"
    r"give a brief answer\.?|"
    r"provide a short answer\.?|"
    r"be concise\.?|"
    r"keep it brief\.?|"
    r"ensure brevity in your (?:answer|response)\.?|"
    r"write a very short (?:answer|response)\.?|"
    r"give a very brief (?:answer|response)\.?|"
    r"answer with the option's letter from the given choices directly\.?|"
    r"answer with the letter\.?"
    r")\s*$"
)

_CHOICE_LINE_RE = re.compile(r"^\s*([A-E])[\.\):]\s*(.+?)\s*$")


def _clean_whitespace(text: str) -> str:
    text = text.replace("<image>", " ").replace("<|image|>", " ")
    return re.sub(r"\s+", " ", text).strip()


def format_qa_as_caption(user_text: str, assistant_text: str) -> str:
    """Convert Cauldron VQA (ChartQA/DocVQA/OCR-VQA/AI2D) into clean descriptive text.

    - Strips instruction boilerplate (e.g. 'Short answer required.').
    - Resolves multiple-choice letter answers ('B') back to the actual option text
      ('Carbon dioxide') so the embedding model learns real visual semantics instead
      of meaningless option letters.
    """
    ans = _clean_whitespace(assistant_text)
    if not ans:
        return ""

    raw_user = user_text.replace("<image>", "").strip()
    raw_user = _BOILERPLATE_LINES_RE.sub("", raw_user).strip()

    # Check if this is an AI2D-style multiple-choice question
    if "Choices:" in raw_user or "\nA." in raw_user or "\nA:" in raw_user:
        lines = [ln.strip() for ln in raw_user.splitlines() if ln.strip()]
        q_lines: list[str] = []
        choices: dict[str, str] = {}
        in_choices = False
        for ln in lines:
            if ln.lower().startswith("choices"):
                in_choices = True
                continue
            m = _CHOICE_LINE_RE.match(ln)
            if m:
                in_choices = True
                choices[m.group(1).upper()] = m.group(2).strip()
            elif not in_choices:
                q_lines.append(re.sub(r"(?i)^question:\s*", "", ln))

        ans_key = ans.strip().rstrip(".").upper()
        if ans_key in choices:
            ans = choices[ans_key]
        q_clean = _clean_whitespace(" ".join(q_lines))
        if q_clean:
            if not q_clean.endswith(("?", ".", ":")):
                q_clean += "?"
            return f"{q_clean} {ans}"
        return ans

    q_clean = _clean_whitespace(re.sub(r"(?i)^question:\s*", "", raw_user))
    if not q_clean:
        return ans
    if not q_clean.endswith(("?", ".", ":")):
        q_clean += "?"
    return f"{q_clean} {ans}"


def extract_image_and_captions(
    row: dict[str, Any],
    adapter: AdapterName,
) -> tuple[Any, list[str]]:
    """Extract ``(raw_image_or_bytes, list_of_clean_captions)`` for any verified adapter."""
    if adapter == "llava_recap":
        img = row.get("image")
        convs = row.get("conversations") or []
        caps: list[str] = []
        for turn in convs:
            role = str(turn.get("from", "")).lower()
            if role in {"gpt", "assistant"}:
                val = _clean_whitespace(str(turn.get("value", "")))
                if len(val) >= 4:
                    caps.append(val)
        return img, caps

    if adapter == "wds_jpg_txt":
        img = row.get("jpg") or row.get("image") or row.get("png")
        txt = _clean_whitespace(str(row.get("txt", "")))
        return img, ([txt] if len(txt) >= 4 else [])

    if adapter == "coco_answer":
        img = row.get("image")
        raw_ans = row.get("answer") or row.get("captions") or []
        if isinstance(raw_ans, str):
            raw_ans = [raw_ans]
        caps = [_clean_whitespace(str(c)) for c in raw_ans if len(_clean_whitespace(str(c))) >= 4]
        return img, caps

    if adapter == "flickr_caption":
        img = row.get("image")
        raw_cap = row.get("caption") or []
        if isinstance(raw_cap, str):
            raw_cap = [raw_cap]
        caps = [_clean_whitespace(str(c)) for c in raw_cap if len(_clean_whitespace(str(c))) >= 4]
        return img, caps

    if adapter == "docci_text":
        img = row.get("image") or row.get("image_file")
        txt = _clean_whitespace(str(row.get("text") or row.get("description") or ""))
        return img, ([txt] if len(txt) >= 4 else [])

    if adapter == "cauldron_caption":
        imgs = row.get("images") or []
        img = imgs[0] if isinstance(imgs, list) and imgs else row.get("image")
        texts = row.get("texts") or []
        caps = []
        for t in texts:
            val = _clean_whitespace(str(t.get("assistant", "")))
            if len(val) >= 4:
                caps.append(val)
        return img, caps

    if adapter == "cauldron_qa":
        imgs = row.get("images") or []
        img = imgs[0] if isinstance(imgs, list) and imgs else row.get("image")
        texts = row.get("texts") or []
        qa_caps: list[str] = []
        for t in texts:
            c = format_qa_as_caption(str(t.get("user", "")), str(t.get("assistant", "")))
            if len(c) >= 4:
                qa_caps.append(c)
        if not qa_caps:
            return img, []
        # Primary caption merges up to 2 Q&As for richer context; keep individual ones too
        primary = " ".join(qa_caps[:2]) if len(qa_caps) > 1 else qa_caps[0]
        all_caps = [primary] + [c for c in qa_caps if c != primary]
        return img, all_caps

    raise ValueError(f"Unsupported adapter: {adapter!r}")


def _decode_to_pil(img_obj: Any):
    if PILImage is None:
        raise ImportError("Pillow (PIL) is required to build the local image-text cache. Run: pip install pillow")
    if isinstance(img_obj, PILImage.Image):
        return img_obj.convert("RGB")
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        return PILImage.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
    if isinstance(img_obj, (bytes, bytearray)):
        return PILImage.open(io.BytesIO(img_obj)).convert("RGB")
    if isinstance(img_obj, (str, Path)):
        with PILImage.open(img_obj) as im:
            return im.convert("RGB")
    raise TypeError(f"Cannot decode image object of type {type(img_obj)!r}")


# ----------------------------------------------------------------------
# Resumable Per-Source Streaming & Sharded JPEG Caching
# ----------------------------------------------------------------------


def _cache_single_source(
    spec: EmbedSourceSpec,
    output_dir: Path,
    image_max_side: int = 384,
    jpeg_quality: int = 90,
    files_per_shard: int = 1000,
    storage_format: Literal["jpeg", "pack"] = "jpeg",
    pack_shard_mb: int = 512,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Stream one HF source into either NTFS-sharded JPEGs or indexed binary ``.bin`` packs."""
    import datasets as hf_datasets
    from datasets import load_dataset

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    sources_dir = output_dir / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = sources_dir / f"{spec.name}.jsonl"
    done_flag = sources_dir / f"{spec.name}.DONE"

    existing: list[dict[str, Any]] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    existing.append(json.loads(line))
                except json.JSONDecodeError:
                    break

    if done_flag.exists() and len(existing) > 0:
        if verbose:
            print(
                f"  [Skip DONE] {spec.name:30s} ({spec.domain:12s}) | {len(existing):7,} cached",
                flush=True,
            )
        return existing[: spec.target_samples]

    if len(existing) >= spec.target_samples:
        done_flag.write_text(f"{len(existing)}\n", encoding="utf-8")
        return existing[: spec.target_samples]

    already = len(existing)
    if verbose:
        print(
            f"  [Streaming] {spec.name:30s} ({spec.domain:12s}) | repo={spec.hf_repo}"
            f"{'/' + spec.hf_config if spec.hf_config else ''} [{spec.split}] | "
            f"have {already:,} / target {spec.target_samples:,} ({storage_format}, max={image_max_side}px)",
            flush=True,
        )

    ds = load_dataset(spec.hf_repo, spec.hf_config, split=spec.split, streaming=True)
    # Keep raw image bytes on Parquet datasets to avoid redundant double-decoding
    if spec.adapter != "wds_jpg_txt" and hasattr(ds, "features") and ds.features is not None:
        for col, feat in list(ds.features.items()):
            if isinstance(feat, hf_datasets.Image):
                ds = ds.cast_column(col, hf_datasets.Image(decode=False))
            elif isinstance(feat, hf_datasets.Sequence) and isinstance(feat.feature, hf_datasets.Image):
                ds = ds.cast_column(col, hf_datasets.Sequence(hf_datasets.Image(decode=False)))

    rows_to_skip = spec.skip_samples + already
    if rows_to_skip > 0:
        ds = ds.skip(rows_to_skip)

    records = list(existing)
    written_since_log = 0

    # Prepare resumable binary pack handle if storage_format == "pack"
    pack_fh: Any = None
    pack_shard_idx = 0
    pack_rel = ""
    pack_offset = 0
    pack_max_bytes = max(32, int(pack_shard_mb)) * 1024 * 1024

    def _open_pack_shard(shard_idx: int, resume_offset: int | None = None) -> None:
        nonlocal pack_fh, pack_shard_idx, pack_rel, pack_offset
        if pack_fh is not None:
            pack_fh.flush()
            pack_fh.close()
        pack_shard_idx = shard_idx
        pack_rel = f"packs/{spec.name}_{shard_idx:03d}.bin"
        pack_abs = output_dir / pack_rel
        pack_abs.parent.mkdir(parents=True, exist_ok=True)
        if resume_offset is not None and pack_abs.exists():
            pack_fh = pack_abs.open("r+b")
            pack_fh.seek(resume_offset)
            pack_fh.truncate(resume_offset)
            pack_offset = resume_offset
        else:
            pack_fh = pack_abs.open("wb")
            pack_offset = 0

    if storage_format == "pack":
        if existing and isinstance(existing[-1].get("pack"), list):
            last_rel, last_off, last_len = existing[-1]["pack"]
            # Infer shard index from packs/<name>_<idx>.bin
            stem = Path(str(last_rel)).stem
            try:
                last_idx = int(stem.rsplit("_", 1)[-1])
            except ValueError:
                last_idx = 0
            _open_pack_shard(last_idx, resume_offset=int(last_off) + int(last_len))
        else:
            _open_pack_shard(0)

    try:
        with jsonl_path.open("a", encoding="utf-8") as fout:
            for row in ds:
                if len(records) >= spec.target_samples:
                    break
                try:
                    raw_img, caps = extract_image_and_captions(row, spec.adapter)
                    if raw_img is None or not caps:
                        continue
                    im = _decode_to_pil(raw_img)
                    if im.width < 16 or im.height < 16:
                        continue
                    if max(im.size) > image_max_side:
                        im.thumbnail((image_max_side, image_max_side), PILImage.Resampling.BICUBIC)

                    if storage_format == "pack":
                        buf = io.BytesIO()
                        im.save(buf, format="JPEG", quality=jpeg_quality)
                        jpeg_bytes = buf.getvalue()
                        if pack_offset > 0 and (pack_offset + len(jpeg_bytes)) > pack_max_bytes:
                            _open_pack_shard(pack_shard_idx + 1)
                        off = pack_offset
                        pack_fh.write(jpeg_bytes)
                        pack_offset += len(jpeg_bytes)
                        rec: dict[str, Any] = {
                            "pack": [pack_rel, off, len(jpeg_bytes)],
                            "caption": caps[0],
                            "captions": caps,
                            "domain": spec.domain,
                            "source": spec.name,
                        }
                    else:
                        idx = len(records)
                        shard_id = idx // files_per_shard
                        rel_path = f"images/{spec.name}/{shard_id:04d}/{idx:07d}.jpg"
                        abs_path = output_dir / rel_path
                        abs_path.parent.mkdir(parents=True, exist_ok=True)
                        im.save(abs_path, format="JPEG", quality=jpeg_quality)
                        rec = {
                            "image": rel_path,
                            "caption": caps[0],
                            "captions": caps,
                            "domain": spec.domain,
                            "source": spec.name,
                        }

                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    records.append(rec)
                    written_since_log += 1

                    if written_since_log >= 1000:
                        if pack_fh is not None:
                            pack_fh.flush()
                        fout.flush()
                        written_since_log = 0
                        if verbose:
                            print(
                                f"    -> {spec.name}: {len(records):,}/{spec.target_samples:,}",
                                flush=True,
                            )
                except KeyboardInterrupt:
                    if pack_fh is not None:
                        pack_fh.flush()
                    fout.flush()
                    raise
                except Exception:
                    continue

            if pack_fh is not None:
                pack_fh.flush()
            fout.flush()
    finally:
        if pack_fh is not None:
            pack_fh.close()

    done_flag.write_text(f"{len(records)}\n", encoding="utf-8")
    if verbose:
        print(
            f"  [Complete ] {spec.name:30s} ({spec.domain:12s}) | {len(records):7,} saved",
            flush=True,
        )
    return records


def summarize_embed_mix(preset: str = "milestone2_400k") -> dict[str, Any]:
    """Return exact domain & source breakdown for a 4-pillar mix preset."""
    if preset not in EMBED_MIX_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {list(EMBED_MIX_PRESETS)}")
    sources = EMBED_MIX_PRESETS[preset]
    domain_unique: dict[str, int] = {}
    domain_eff: dict[str, int] = {}
    for s in sources:
        domain_unique[s.domain] = domain_unique.get(s.domain, 0) + s.target_samples
        domain_eff[s.domain] = domain_eff.get(s.domain, 0) + s.target_samples * s.upsample
    total_unique = sum(domain_unique.values())
    total_eff = sum(domain_eff.values())
    kb_per_img = 75.0 if preset == "highres_100k" else 30.0
    return {
        "preset": preset,
        "total_unique_images": total_unique,
        "total_effective_train_rows": total_eff,
        "default_image_max_side": 1024 if preset == "highres_100k" else 384,
        "default_storage_format": "pack" if preset in {"highres_100k", "scale_1m"} else "jpeg",
        "est_image_gb": round((total_unique * kb_per_img) / (1024.0 * 1024.0), 2),
        "est_siglip2_cache_gb": round((total_unique * 1152 * 2 * 2) / (1024.0 ** 3), 2),
        "domain_effective_mix": {
            k: {"rows": v, "pct": round(100.0 * v / max(total_eff, 1), 1)}
            for k, v in domain_eff.items()
        },
        "sources": [asdict(s) for s in sources],
        "val_sources": [asdict(s) for s in VAL_4PILLAR_SOURCES],
    }


def build_4pillar_embed_datamix(
    output_dir: str | Path,
    preset: str = "milestone2_400k",
    sources: list[EmbedSourceSpec] | None = None,
    val_sources: list[EmbedSourceSpec] | None = None,
    image_max_side: int = 384,
    jpeg_quality: int = 90,
    storage_format: Literal["jpeg", "pack"] = "jpeg",
    pack_shard_mb: int = 512,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Build the 4-pillar multimodal local cache (train + unique + multi-domain val).

    Outputs under ``output_dir``:
      - ``packs/<source>_000.bin`` (when ``storage_format="pack"``, zero loose files!)
        OR ``images/<source>/<shard>/<idx>.jpg`` (when ``storage_format="jpeg"``)
      - ``unique_train_manifest.jsonl``: 1 row per unique image (indexed by ``cache_idx``)
        used for 1-pass offline SigLIP-2 teacher caching
      - ``train_manifest.jsonl``: Shuffled training manifest (applying source ``upsample``,
        preserving each row's ``cache_idx`` pointer into the teacher cache!)
      - ``val_manifest.jsonl``: Held-out 3-domain validation set (COCO-2017, DOCCI, TextCaps)
      - ``mix_summary.json``: Exact source/domain counts and metadata
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_specs = sources if sources is not None else EMBED_MIX_PRESETS[preset]
    val_specs = val_sources if val_sources is not None else VAL_4PILLAR_SOURCES

    if verbose:
        print(
            f"[4-Pillar DataMix] Building preset={preset!r} (format={storage_format}, max_side={image_max_side}) -> {out_dir}",
            flush=True,
        )

    unique_train: list[dict[str, Any]] = []
    expanded_train: list[dict[str, Any]] = []
    domain_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}

    for spec in train_specs:
        recs = _cache_single_source(
            spec,
            output_dir=out_dir,
            image_max_side=image_max_side,
            jpeg_quality=jpeg_quality,
            storage_format=storage_format,
            pack_shard_mb=pack_shard_mb,
            verbose=verbose,
        )
        source_counts[spec.name] = len(recs)
        for rec in recs:
            cache_idx = len(unique_train)
            rec_with_idx = dict(rec)
            rec_with_idx["cache_idx"] = cache_idx
            unique_train.append(rec_with_idx)
            for _ in range(max(1, spec.upsample)):
                expanded_train.append(rec_with_idx)
                domain_counts[spec.domain] = domain_counts.get(spec.domain, 0) + 1

    # Shuffle training order deterministically (while keeping cache_idx aligned to unique_train!)
    rng = random.Random(seed)
    rng.shuffle(expanded_train)

    val_records: list[dict[str, Any]] = []
    val_domain_counts: dict[str, int] = {}
    for vspec in val_specs:
        vrecs = _cache_single_source(
            vspec,
            output_dir=out_dir,
            image_max_side=image_max_side,
            jpeg_quality=jpeg_quality,
            storage_format=storage_format,
            pack_shard_mb=pack_shard_mb,
            verbose=verbose,
        )
        for r in vrecs:
            val_records.append(r)
            val_domain_counts[vspec.domain] = val_domain_counts.get(vspec.domain, 0) + 1

    unique_path = out_dir / "unique_train_manifest.jsonl"
    train_path = out_dir / "train_manifest.jsonl"
    val_path = out_dir / "val_manifest.jsonl"

    unique_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in unique_train) + ("\n" if unique_train else ""),
        encoding="utf-8",
    )
    train_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in expanded_train) + ("\n" if expanded_train else ""),
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_records) + ("\n" if val_records else ""),
        encoding="utf-8",
    )

    summary = {
        "preset": preset,
        "storage_format": storage_format,
        "image_max_side": image_max_side,
        "output_dir": str(out_dir),
        "unique_train_manifest": str(unique_path),
        "train_manifest": str(train_path),
        "val_manifest": str(val_path),
        "unique_train_count": len(unique_train),
        "effective_train_count": len(expanded_train),
        "val_count": len(val_records),
        "train_domains": domain_counts,
        "train_sources": source_counts,
        "val_domains": val_domain_counts,
    }
    (out_dir / "mix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if verbose:
        print(
            f"[4-Pillar DataMix] Done! unique={len(unique_train):,}, effective_train={len(expanded_train):,}, "
            f"val={len(val_records):,}",
            flush=True,
        )
    return summary
