"""Image/Text preprocessing, datasets, collation, and optional teacher distillation.

Designed to stay pure PyTorch + NumPy (+ optional Pillow for JPEG/PNG files and
optional HuggingFace ``datasets``/``transformers`` for streaming or distillation),
with zero hard dependency on ``torchvision`` so AMD ROCm Windows setups work out
of the box.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover
    PILImage = None  # type: ignore[assignment]


# ----------------------------------------------------------------------
# Pure-PyTorch Image Preprocessing & Light Augmentation
# ----------------------------------------------------------------------


def decode_jpeg_bytes_rgb(buf: bytes) -> np.ndarray:
    """Decode raw JPEG/PNG bytes into a contiguous uint8 RGB array ``[H, W, 3]``."""
    if PILImage is None:
        raise ImportError("Pillow (PIL) is required to decode packed image bytes.")
    with PILImage.open(io.BytesIO(buf)) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)


class ShardedBinaryPackReader:
    """Pickling-safe O(1) random-access reader for concatenated JPEG ``.bin`` packs.

    Each manifest record carries ``"pack": [rel_shard_path, byte_offset, byte_length]``.
    File handles are opened lazily per worker process and omitted from pickle state so
    PyTorch ``DataLoader(num_workers>0)`` works seamlessly on both Windows (spawn) and
    Linux (fork) with zero loose JPEG files or tar unpacking.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self._handles: dict[str, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        return {"root_dir": self.root_dir}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.root_dir = state["root_dir"]
        self._handles = {}

    def read_bytes(self, pack_ref: Sequence[Any]) -> bytes:
        shard_rel, offset, length = str(pack_ref[0]), int(pack_ref[1]), int(pack_ref[2])
        fh = self._handles.get(shard_rel)
        if fh is None or fh.closed:
            p = Path(shard_rel)
            if not p.is_absolute():
                p = self.root_dir / p
            fh = p.open("rb")
            self._handles[shard_rel] = fh
        fh.seek(offset)
        return fh.read(length)

    def load_rgb(self, pack_ref: Sequence[Any]) -> np.ndarray:
        return decode_jpeg_bytes_rgb(self.read_bytes(pack_ref))

    def close(self) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._handles.clear()


def load_image_rgb_array(image_or_path: Any) -> np.ndarray:
    """Convert a file path, PIL Image, numpy array, or CHW/HWC tensor to uint8 ``[H, W, 3]``."""
    if isinstance(image_or_path, (str, Path)):
        if PILImage is None:
            raise ImportError("Pillow (PIL) is required to load image files from disk.")
        with PILImage.open(image_or_path) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)

    if PILImage is not None and isinstance(image_or_path, PILImage.Image):
        return np.array(image_or_path.convert("RGB"), dtype=np.uint8, copy=True)

    if isinstance(image_or_path, torch.Tensor):
        arr = image_or_path.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] in {1, 3} and arr.shape[2] not in {1, 3}:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0 + 1e-3 and arr.min() >= 0.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return arr

    if isinstance(image_or_path, np.ndarray):
        arr = image_or_path
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0 + 1e-3 and arr.min() >= 0.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    raise TypeError(f"Unsupported image input type: {type(image_or_path)!r}")


def array_to_pil(rgb: np.ndarray):
    """Convert uint8 ``[H, W, 3]`` array to PIL Image (for HF teacher processors)."""
    if PILImage is None:
        raise ImportError("Pillow (PIL) is required to convert images for HuggingFace processors.")
    return PILImage.fromarray(rgb, mode="RGB")


class ImagePreprocessor:
    """Pure-PyTorch image resize, crop, light augmentation, and normalization."""

    def __init__(
        self,
        image_size: int = 256,
        mean: Sequence[float] = (0.5, 0.5, 0.5),
        std: Sequence[float] = (0.5, 0.5, 0.5),
        train: bool = False,
        crop_scale: tuple[float, float] = (0.75, 1.0),
        hflip_prob: float = 0.0,
        color_jitter: float = 0.1,
    ) -> None:
        self.image_size = int(image_size)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.train = train
        self.crop_scale = crop_scale
        self.hflip_prob = float(hflip_prob)
        self.color_jitter = float(color_jitter)

    def _random_crop(self, img: torch.Tensor) -> torch.Tensor:
        # img: [3, H, W]
        _, h, w = img.shape
        area = h * w
        lo, hi = self.crop_scale
        for _ in range(8):
            target_area = random.uniform(lo, hi) * area
            aspect = random.uniform(0.85, 1.15)
            ch = int(round(math.sqrt(target_area / aspect)))
            cw = int(round(math.sqrt(target_area * aspect)))
            if 0 < ch <= h and 0 < cw <= w:
                top = random.randint(0, h - ch)
                left = random.randint(0, w - cw)
                return img[:, top : top + ch, left : left + cw]
        return self._center_square_crop(img)

    @staticmethod
    def _center_square_crop(img: torch.Tensor) -> torch.Tensor:
        _, h, w = img.shape
        side = min(h, w)
        top = (h - side) // 2
        left = (w - side) // 2
        return img[:, top : top + side, left : left + side]

    def __call__(self, image_or_path: Any) -> torch.Tensor:
        rgb = load_image_rgb_array(image_or_path)
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0

        if self.train:
            if self.crop_scale[0] < 1.0:
                t = self._random_crop(t)
            if self.hflip_prob > 0.0 and random.random() < self.hflip_prob:
                t = torch.flip(t, dims=[2])
        else:
            t = self._center_square_crop(t)

        if t.shape[1] != self.image_size or t.shape[2] != self.image_size:
            t = F.interpolate(
                t.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)

        if self.train and self.color_jitter > 0.0:
            cj = self.color_jitter
            # Mild brightness + contrast jitter
            b_factor = 1.0 + random.uniform(-cj, cj)
            c_factor = 1.0 + random.uniform(-cj, cj)
            mean_val = t.mean(dim=(1, 2), keepdim=True)
            t = (t - mean_val) * c_factor + mean_val * b_factor
            t = t.clamp(0.0, 1.0)

        return (t - self.mean) / self.std


# ----------------------------------------------------------------------
# Synthetic Visual Concept Dataset (Zero-Download Local Sanity & Testing)
# ----------------------------------------------------------------------


_SYNTH_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (225, 50, 50),
    "blue": (45, 110, 235),
    "green": (45, 195, 85),
    "yellow": (240, 215, 45),
    "purple": (165, 65, 225),
    "orange": (245, 135, 35),
    "cyan": (40, 215, 225),
    "pink": (240, 105, 175),
}

_SYNTH_BACKGROUNDS: dict[str, tuple[int, int, int]] = {
    "dark": (22, 24, 30),
    "light": (235, 238, 242),
    "navy": (18, 32, 68),
    "cream": (245, 235, 210),
}

_SYNTH_SHAPES: tuple[str, ...] = ("circle", "square", "triangle", "diamond", "cross")
_SYNTH_POSITIONS: dict[str, tuple[float, float]] = {
    "in the center": (0.5, 0.5),
    "on the left": (0.28, 0.5),
    "on the right": (0.72, 0.5),
    "at the top": (0.5, 0.28),
    "at the bottom": (0.5, 0.72),
}


def _draw_shape(
    canvas: np.ndarray,
    shape: str,
    color: tuple[int, int, int],
    cx: float,
    cy: float,
    radius: float,
) -> None:
    h, w, _ = canvas.shape
    yy, xx = np.ogrid[:h, :w]
    dx = xx - cx
    dy = yy - cy

    if shape == "circle":
        mask = (dx * dx + dy * dy) <= (radius * radius)
    elif shape == "square":
        mask = (np.abs(dx) <= radius) & (np.abs(dy) <= radius)
    elif shape == "diamond":
        mask = (np.abs(dx) + np.abs(dy)) <= (radius * 1.25)
    elif shape == "cross":
        bar = radius * 0.35
        mask = ((np.abs(dx) <= bar) & (np.abs(dy) <= radius)) | (
            (np.abs(dy) <= bar) & (np.abs(dx) <= radius)
        )
    elif shape == "triangle":
        # Upright equilateral-ish triangle centered near (cx, cy)
        top_y = cy - radius
        bot_y = cy + radius
        rel_y = (yy - top_y) / max(bot_y - top_y, 1.0)
        half_w = np.clip(rel_y, 0.0, 1.0) * (radius * 1.15)
        mask = (yy >= top_y) & (yy <= bot_y) & (np.abs(dx) <= half_w)
    else:
        mask = (dx * dx + dy * dy) <= (radius * radius)

    canvas[mask] = color


class SyntheticImageTextDataset(Dataset):
    """Procedural RGB visual-concept dataset for instant local SigLIP training & tests.

    Renders deterministic scenes with combinations of colors, shapes, sizes,
    positions, and backgrounds, paired with natural-language captions. Ideal for
    verifying gradient flow, GradCache, distillation, and retrieval Recall@1 in
    seconds without downloading gigabytes of external images.
    """

    def __init__(
        self,
        num_samples: int = 2000,
        image_size: int = 128,
        seed: int = 42,
        transform: Callable[[Any], torch.Tensor] | None = None,
        return_raw: bool = False,
    ) -> None:
        self.num_samples = int(num_samples)
        self.image_size = int(image_size)
        self.seed = int(seed)
        self.transform = transform
        self.return_raw = return_raw

        color_names = list(_SYNTH_COLORS.keys())
        bg_names = list(_SYNTH_BACKGROUNDS.keys())
        pos_names = list(_SYNTH_POSITIONS.keys())

        rng = random.Random(seed)
        self.specs: list[dict[str, Any]] = []
        for _ in range(self.num_samples):
            bg = rng.choice(bg_names)
            n_objs = 1 if rng.random() < 0.65 else 2
            if n_objs == 1:
                col = rng.choice(color_names)
                shp = rng.choice(_SYNTH_SHAPES)
                pos = rng.choice(pos_names)
                sz = rng.choice(["small", "large"])
                caption = f"a {sz} {col} {shp} {pos} on a {bg} background"
                self.specs.append(
                    {
                        "bg": bg,
                        "objs": [(col, shp, pos, sz)],
                        "caption": caption,
                    }
                )
            else:
                c1, c2 = rng.sample(color_names, 2)
                s1, s2 = rng.choice(_SYNTH_SHAPES), rng.choice(_SYNTH_SHAPES)
                caption = (
                    f"a {c1} {s1} on the left and a {c2} {s2} on the right "
                    f"on a {bg} background"
                )
                self.specs.append(
                    {
                        "bg": bg,
                        "objs": [
                            (c1, s1, "on the left", "small"),
                            (c2, s2, "on the right", "small"),
                        ],
                        "caption": caption,
                    }
                )

    def __len__(self) -> int:
        return self.num_samples

    def _render(self, spec: dict[str, Any]) -> np.ndarray:
        sz = self.image_size
        canvas = np.empty((sz, sz, 3), dtype=np.uint8)
        canvas[:, :] = _SYNTH_BACKGROUNDS[spec["bg"]]
        for col, shp, pos, size_name in spec["objs"]:
            fx, fy = _SYNTH_POSITIONS[pos]
            radius = sz * (0.21 if size_name == "large" else 0.13)
            _draw_shape(canvas, shp, _SYNTH_COLORS[col], fx * sz, fy * sz, radius)
        return canvas

    def __getitem__(self, idx: int) -> dict[str, Any]:
        spec = self.specs[idx]
        rgb = self._render(spec)
        pixel_values = self.transform(rgb) if self.transform is not None else (
            torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
        )
        item: dict[str, Any] = {
            "pixel_values": pixel_values,
            "caption": spec["caption"],
            "index": idx,
        }
        if self.return_raw:
            item["raw_rgb"] = rgb
        return item


# ----------------------------------------------------------------------
# Local Manifest & HuggingFace Cached Image-Text Datasets
# ----------------------------------------------------------------------


class LocalManifestImageTextDataset(Dataset):
    """Dataset backed by a JSONL/JSON manifest of ``{"image": ..., "caption": ...}``.

    Supports optional offline precomputed teacher embeddings stored in
    ``teacher_cache_path`` (safetensors with ``image_embeds`` & ``text_embeds``
    aligned by row index) for zero-VRAM-overhead local distillation.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        image_root: str | Path | None = None,
        transform: Callable[[Any], torch.Tensor] | None = None,
        teacher_cache_path: str | Path | None = None,
        return_raw: bool = False,
        max_samples: int | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.image_root = Path(image_root) if image_root is not None else self.manifest_path.parent
        self.transform = transform
        self.return_raw = return_raw
        self._pack_reader = ShardedBinaryPackReader(self.image_root)

        raw_text = self.manifest_path.read_text(encoding="utf-8").strip()
        if raw_text.startswith("["):
            records = json.loads(raw_text)
        else:
            records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        if max_samples is not None:
            records = records[:max_samples]
        self.records: list[dict[str, Any]] = records

        self.teacher_img: Any = None
        self.teacher_txt: Any = None
        self.teacher_embed_dim: int | None = None
        if teacher_cache_path is not None:
            tc_path = Path(teacher_cache_path)
            if tc_path.is_dir():
                img_npy = tc_path / "image_embeds.npy"
                txt_npy = tc_path / "text_embeds.npy"
                if not (img_npy.exists() and txt_npy.exists()):
                    raise FileNotFoundError(
                        f"Memmap teacher cache dir {tc_path} missing image_embeds.npy / text_embeds.npy"
                    )
                self.teacher_img = np.load(str(img_npy), mmap_mode="r")
                self.teacher_txt = np.load(str(txt_npy), mmap_mode="r")
            else:
                cache = load_safetensors(str(tc_path))
                self.teacher_img = cache["image_embeds"]
                self.teacher_txt = cache["text_embeds"]

            self.teacher_embed_dim = int(self.teacher_img.shape[-1])
            max_idx = max((int(r.get("cache_idx", i)) for i, r in enumerate(self.records)), default=-1)
            if len(self.teacher_img) <= max_idx:
                raise ValueError(
                    f"Teacher cache has {len(self.teacher_img)} rows, fewer than required max cache_idx={max_idx}."
                )

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_image_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p
        return self.image_root / p

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        if "pack" in rec and rec["pack"] is not None:
            rgb = self._pack_reader.load_rgb(rec["pack"])
        else:
            img_path = self._resolve_image_path(rec["image"])
            rgb = load_image_rgb_array(img_path)

        # When offline teacher cache is active, always use the primary caption embedded by the teacher
        if self.teacher_img is not None:
            caption = str(rec.get("caption", rec.get("text", ""))).strip()
        elif "captions" in rec and isinstance(rec["captions"], list) and rec["captions"]:
            caption = str(random.choice(rec["captions"])).strip()
        else:
            caption = str(rec.get("caption", rec.get("text", ""))).strip()

        pixel_values = self.transform(rgb) if self.transform is not None else (
            torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
        )
        item: dict[str, Any] = {
            "pixel_values": pixel_values,
            "caption": caption,
            "domain": str(rec.get("domain", "default")),
            "index": idx,
        }
        if self.return_raw:
            item["raw_rgb"] = rgb
        if self.teacher_img is not None and self.teacher_txt is not None:
            c_idx = int(rec.get("cache_idx", idx))
            ti = self.teacher_img[c_idx]
            tt = self.teacher_txt[c_idx]
            item["teacher_image_embed"] = (
                ti if isinstance(ti, torch.Tensor) else torch.from_numpy(np.array(ti, copy=True))
            )
            item["teacher_text_embed"] = (
                tt if isinstance(tt, torch.Tensor) else torch.from_numpy(np.array(tt, copy=True))
            )
        return item


def prepare_hf_image_text_cache(
    dataset_name: str,
    cache_dir: str | Path,
    split: str = "train",
    config_name: str | None = None,
    image_col: str = "image",
    caption_col: str = "caption",
    max_samples: int = 10000,
    val_samples: int = 500,
    image_max_side: int = 384,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Stream a HuggingFace image-text dataset once into a fast local JPEG + JSONL cache.

    Saves ``train_manifest.jsonl``, ``val_manifest.jsonl``, and resized JPEGs under
    ``cache_dir/images/`` so multi-epoch local Radeon 890M training reads purely from
    SSD at full speed without hitting the network again.
    """
    from datasets import load_dataset

    if PILImage is None:
        raise ImportError("Pillow (PIL) is required to cache HuggingFace image datasets.")

    cache_dir = Path(cache_dir)
    img_dir = cache_dir / "images"
    train_manifest = cache_dir / "train_manifest.jsonl"
    val_manifest = cache_dir / "val_manifest.jsonl"

    if train_manifest.exists() and val_manifest.exists():
        return train_manifest, val_manifest

    img_dir.mkdir(parents=True, exist_ok=True)
    total_needed = max_samples + val_samples
    ds = load_dataset(dataset_name, config_name, split=split, streaming=True)

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(records) >= total_needed:
            break
        im = row.get(image_col)
        cap = row.get(caption_col)
        if im is None or cap is None:
            continue

        if isinstance(cap, list):
            captions = [str(c).strip() for c in cap if str(c).strip()]
            if not captions:
                continue
        else:
            c_str = str(cap).strip()
            if not c_str:
                continue
            captions = [c_str]

        try:
            if not isinstance(im, PILImage.Image):
                im = array_to_pil(load_image_rgb_array(im))
            im = im.convert("RGB")
            if max(im.size) > image_max_side:
                im.thumbnail((image_max_side, image_max_side), PILImage.Resampling.BICUBIC)
            rel_name = f"images/{len(records):07d}.jpg"
            im.save(cache_dir / rel_name, format="JPEG", quality=92)
            records.append(
                {
                    "image": rel_name,
                    "caption": captions[0],
                    "captions": captions,
                }
            )
        except Exception:
            continue

    rng = random.Random(seed)
    rng.shuffle(records)
    n_val = min(val_samples, max(1, len(records) // 10))
    val_recs = records[:n_val]
    train_recs = records[n_val:]

    train_manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n",
        encoding="utf-8",
    )
    val_manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs) + "\n",
        encoding="utf-8",
    )
    return train_manifest, val_manifest


# ----------------------------------------------------------------------
# Batch Collation (with Multi-Positive Mask + Optional Teacher Passthrough)
# ----------------------------------------------------------------------


class ImageTextCollator:
    """Tokenize & pad captions alongside stacked image tensors for ``DataLoader``."""

    def __init__(
        self,
        tokenizer: Any,
        max_text_len: int = 128,
        pad_to_multiple: int = 8,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_text_len = int(max_text_len)
        self.pad_to_multiple = int(pad_to_multiple)
        self.pad_id = int(getattr(tokenizer, "pad_id", 0))

    def _encode_texts(self, captions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self.tokenizer, "encode_batch"):
            encoded = self.tokenizer.encode_batch(captions, add_special_tokens=False)
        else:
            encoded = [self.tokenizer.encode(c, add_special_tokens=False) for c in captions]

        # Truncate and guard empty sequences
        bos_id = getattr(self.tokenizer, "bos_id", None)
        eos_id = getattr(self.tokenizer, "eos_id", None)
        seqs: list[list[int]] = []
        for ids in encoded:
            toks = list(ids[: self.max_text_len])
            if not toks:
                toks = [bos_id if bos_id is not None else (eos_id if eos_id is not None else 1)]
            seqs.append(toks)

        max_len = max(len(s) for s in seqs)
        if self.pad_to_multiple > 1:
            max_len = min(
                self.max_text_len,
                int(math.ceil(max_len / self.pad_to_multiple) * self.pad_to_multiple),
            )
            max_len = max(max_len, max(len(s) for s in seqs))

        bsz = len(seqs)
        input_ids = torch.full((bsz, max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        for i, toks in enumerate(seqs):
            n = len(toks)
            input_ids[i, :n] = torch.tensor(toks, dtype=torch.long)
            attention_mask[i, :n] = True
        return input_ids, attention_mask

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
        captions = [item["caption"] for item in batch]
        input_ids, attention_mask = self._encode_texts(captions)

        # Build exact multi-positive mask so identical captions in a batch aren't penalized as negatives
        bsz = len(captions)
        pos_mask = torch.eye(bsz, dtype=torch.bool)
        for i in range(bsz):
            ci = captions[i]
            for j in range(i + 1, bsz):
                if ci == captions[j]:
                    pos_mask[i, j] = True
                    pos_mask[j, i] = True

        out: dict[str, Any] = {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "positive_mask": pos_mask,
            "captions": captions,
            "domains": [str(item.get("domain", "default")) for item in batch],
            "indices": torch.tensor([item.get("index", i) for i, item in enumerate(batch)], dtype=torch.long),
        }
        if "raw_rgb" in batch[0]:
            out["raw_rgbs"] = [item["raw_rgb"] for item in batch]
        if "teacher_image_embed" in batch[0]:
            out["teacher_image_embeds"] = torch.stack([item["teacher_image_embed"] for item in batch], dim=0)
            out["teacher_text_embeds"] = torch.stack([item["teacher_text_embed"] for item in batch], dim=0)
        return out


# ----------------------------------------------------------------------
# Optional Frozen HuggingFace Teacher (SigLIP / SigLIP-2 / CLIP)
# ----------------------------------------------------------------------


class FrozenHFTeacher:
    """Frozen HuggingFace vision-language teacher for optional distillation.

    Supports any CLIP, SigLIP, or SigLIP-2 model via ``AutoModel`` + ``AutoProcessor``
    (e.g., ``google/siglip-base-patch16-224`` or ``google/siglip2-base-patch16-224``).
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import AutoModel, AutoProcessor

        self.model_name = model_name_or_path
        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path, torch_dtype=self.dtype)
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Infer teacher projection dimension & max text length
        cfg = self.model.config
        self.embed_dim = int(
            getattr(cfg, "projection_dim", None)
            or getattr(getattr(cfg, "text_config", None), "projection_size", None)
            or getattr(getattr(cfg, "vision_config", None), "hidden_size", None)
            or 768
        )
        self.max_text_length: int | None = getattr(
            getattr(cfg, "text_config", None), "max_position_embeddings", None
        )

        # Detect standard SigLIP/SigLIP-2 square-resize processor for fast GPU normalization
        # (bit-exact to SiglipImageProcessor, avoids slow single-threaded float32 Python loops)
        self._fast_img_size: tuple[int, int] | None = None
        self._fast_resample: int = 2  # PIL.Image.Resampling.BILINEAR
        self._fast_rescale: float = 1.0 / 255.0
        self._fast_mean: torch.Tensor | None = None
        self._fast_std: torch.Tensor | None = None
        self._fast_tokenizer: Any = getattr(self.processor, "tokenizer", None)

        img_proc = getattr(self.processor, "image_processor", None)
        if img_proc is not None and self._fast_tokenizer is not None:
            size = getattr(img_proc, "size", None)
            do_resize = bool(getattr(img_proc, "do_resize", False))
            do_crop = bool(getattr(img_proc, "do_center_crop", False))
            do_rescale = bool(getattr(img_proc, "do_rescale", True))
            do_norm = bool(getattr(img_proc, "do_normalize", True))
            h_sz = size.get("height") if isinstance(size, dict) else getattr(size, "height", None)
            w_sz = size.get("width") if isinstance(size, dict) else getattr(size, "width", None)
            if (
                do_resize
                and not do_crop
                and do_rescale
                and do_norm
                and h_sz is not None
                and w_sz is not None
            ):
                self._fast_img_size = (int(h_sz), int(w_sz))
                self._fast_resample = int(getattr(img_proc, "resample", 2))
                self._fast_rescale = float(getattr(img_proc, "rescale_factor", 1.0 / 255.0))
                self._fast_mean = torch.tensor(
                    list(getattr(img_proc, "image_mean", [0.5, 0.5, 0.5])),
                    dtype=torch.float32,
                    device=self.device,
                ).view(1, 3, 1, 1)
                self._fast_std = torch.tensor(
                    list(getattr(img_proc, "image_std", [0.5, 0.5, 0.5])),
                    dtype=torch.float32,
                    device=self.device,
                ).view(1, 3, 1, 1)

    @property
    def fast_image_size(self) -> tuple[int, int] | None:
        """Return ``(H, W)`` if fast multi-threaded PIL resize + GPU normalize is active."""
        return self._fast_img_size

    @torch.no_grad()
    def encode(
        self,
        raw_rgbs: Sequence[np.ndarray],
        captions: Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._fast_img_size is not None and self._fast_mean is not None and self._fast_std is not None:
            th, tw = self._fast_img_size
            ready: list[np.ndarray] = []
            for rgb in raw_rgbs:
                if rgb.shape[0] == th and rgb.shape[1] == tw and rgb.dtype == np.uint8:
                    ready.append(rgb)
                else:
                    im = array_to_pil(rgb).resize((tw, th), resample=self._fast_resample)
                    ready.append(np.array(im, dtype=np.uint8, copy=True))
            arr = np.stack(ready, axis=0)  # [B, H, W, 3] uint8
            pv = torch.from_numpy(arr).to(self.device, non_blocking=True)
            pv = pv.permute(0, 3, 1, 2).float() * self._fast_rescale
            pv = ((pv - self._fast_mean) / self._fast_std).to(self.dtype)

            tok_kwargs: dict[str, Any] = {
                "padding": "max_length",
                "truncation": True,
                "return_tensors": "pt",
            }
            if self.max_text_length is not None:
                tok_kwargs["max_length"] = int(self.max_text_length)
            tok_out = self._fast_tokenizer(list(captions), **tok_kwargs)
            inputs: dict[str, Any] = {"pixel_values": pv}
            for k, v in tok_out.items():
                inputs[k] = v.to(self.device, non_blocking=True)
        else:
            pil_images = [array_to_pil(rgb) for rgb in raw_rgbs]
            proc_kwargs: dict[str, Any] = {
                "text": list(captions),
                "images": pil_images,
                "padding": "max_length",
                "truncation": True,
                "return_tensors": "pt",
            }
            if self.max_text_length is not None:
                proc_kwargs["max_length"] = int(self.max_text_length)
            inputs = self.processor(**proc_kwargs)
            inputs = {
                k: (v.to(self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device))
                for k, v in inputs.items()
            }
        img_feats = self.model.get_image_features(pixel_values=inputs["pixel_values"])
        txt_kwargs = {"input_ids": inputs["input_ids"]}
        if "attention_mask" in inputs:
            txt_kwargs["attention_mask"] = inputs["attention_mask"]
        txt_feats = self.model.get_text_features(**txt_kwargs)

        # Handle HF model outputs that wrap tensors in a dataclass
        if not isinstance(img_feats, torch.Tensor):
            img_feats = getattr(img_feats, "pooler_output", img_feats[0])
        if not isinstance(txt_feats, torch.Tensor):
            txt_feats = getattr(txt_feats, "pooler_output", txt_feats[0])

        img_feats = F.normalize(img_feats.float(), p=2, dim=-1)
        txt_feats = F.normalize(txt_feats.float(), p=2, dim=-1)
        return img_feats, txt_feats


def precompute_teacher_cache(
    dataset: Dataset,
    teacher: FrozenHFTeacher,
    output_path: str | Path,
    batch_size: int = 64,
) -> Path:
    """Precompute and save L2-normalized teacher embeddings to safetensors for zero-VRAM distillation."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_img: list[torch.Tensor] = []
    all_txt: list[torch.Tensor] = []
    n = len(dataset)  # type: ignore[arg-type]

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        rgbs: list[np.ndarray] = []
        caps: list[str] = []
        for idx in range(start, end):
            row = dataset[idx]
            if "raw_rgb" not in row:
                raise ValueError("Dataset must be instantiated with return_raw=True for teacher caching.")
            rgbs.append(row["raw_rgb"])
            caps.append(row["caption"])
        t_img, t_txt = teacher.encode(rgbs, caps)
        all_img.append(t_img.cpu().to(torch.float16))
        all_txt.append(t_txt.cpu().to(torch.float16))

    save_safetensors(
        {
            "image_embeds": torch.cat(all_img, dim=0).contiguous(),
            "text_embeds": torch.cat(all_txt, dim=0).contiguous(),
        },
        str(output_path),
    )
    return output_path


def precompute_teacher_cache_memmap(
    manifest_path: str | Path,
    teacher: FrozenHFTeacher,
    cache_dir: str | Path,
    image_root: str | Path | None = None,
    batch_size: int = 64,
    flush_every: int = 2048,
    num_workers: int = 8,
    verbose: bool = True,
) -> Path:
    """Resumable, low-RAM memmap offline teacher caching for 100K-500K+ image-text pairs.

    Writes ``image_embeds.npy`` and ``text_embeds.npy`` (float16, L2-normalized) plus
    ``meta.json`` under ``cache_dir``. Safe to interrupt with Ctrl+C and resume anytime!
    Uses multi-threaded JPEG decoding so cloud GPUs (L40S/H100) stay saturated.
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time

    manifest_path = Path(manifest_path)
    img_root = Path(image_root) if image_root is not None else manifest_path.parent
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    raw_text = manifest_path.read_text(encoding="utf-8").strip()
    if raw_text.startswith("["):
        records = json.loads(raw_text)
    else:
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    total_rows = len(records)
    dim = int(teacher.embed_dim)
    img_npy = cache_dir / "image_embeds.npy"
    txt_npy = cache_dir / "text_embeds.npy"
    meta_path = cache_dir / "meta.json"

    start_row = 0
    if meta_path.exists() and img_npy.exists() and txt_npy.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("total_rows") == total_rows
            and meta.get("embed_dim") == dim
            and meta.get("teacher") == teacher.model_name
        ):
            start_row = int(meta.get("completed_rows", 0))
            if start_row >= total_rows:
                if verbose:
                    print(
                        f"[TeacherCache] Already complete ({total_rows:,} rows, dim={dim}) at {cache_dir}",
                        flush=True,
                    )
                return cache_dir
            img_mm = np.lib.format.open_memmap(str(img_npy), mode="r+")
            txt_mm = np.lib.format.open_memmap(str(txt_npy), mode="r+")
        else:
            start_row = 0
            img_mm = np.lib.format.open_memmap(str(img_npy), mode="w+", dtype=np.float16, shape=(total_rows, dim))
            txt_mm = np.lib.format.open_memmap(str(txt_npy), mode="w+", dtype=np.float16, shape=(total_rows, dim))
    else:
        img_mm = np.lib.format.open_memmap(str(img_npy), mode="w+", dtype=np.float16, shape=(total_rows, dim))
        txt_mm = np.lib.format.open_memmap(str(txt_npy), mode="w+", dtype=np.float16, shape=(total_rows, dim))

    def _write_meta(done: int) -> None:
        meta_path.write_text(
            json.dumps(
                {
                    "teacher": teacher.model_name,
                    "manifest": str(manifest_path),
                    "total_rows": total_rows,
                    "completed_rows": done,
                    "embed_dim": dim,
                    "dtype": "float16",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if verbose:
        est_gb = (total_rows * dim * 2 * 2) / (1024.0 ** 3)
        print(
            f"[TeacherCache] {teacher.model_name} (dim={dim}) | {start_row:,}/{total_rows:,} rows "
            f"(~{est_gb:.2f} GB fp16 memmap) -> {cache_dir}",
            flush=True,
        )

    t0 = time.perf_counter()
    processed_now = 0
    last_flush = start_row

    fast_hw = getattr(teacher, "fast_image_size", None)
    fast_resample = int(getattr(teacher, "_fast_resample", 2))
    tls = threading.local()
    all_handles: list[Any] = []
    handles_lock = threading.Lock()

    def _get_pack_fh(shard_rel: str) -> Any:
        cache = getattr(tls, "handles", None)
        if cache is None:
            cache = {}
            tls.handles = cache
        fh = cache.get(shard_rel)
        if fh is None or fh.closed:
            sp = Path(shard_rel)
            if not sp.is_absolute():
                sp = img_root / sp
            fh = sp.open("rb")
            cache[shard_rel] = fh
            with handles_lock:
                all_handles.append(fh)
        return fh

    def _load_one(i: int) -> tuple[np.ndarray, str]:
        rec = records[i]
        cap = str(rec.get("caption", rec.get("text", ""))).strip() or "image"
        if "pack" in rec and rec["pack"] is not None:
            shard_rel, offset, length = str(rec["pack"][0]), int(rec["pack"][1]), int(rec["pack"][2])
            fh = _get_pack_fh(shard_rel)
            fh.seek(offset)
            buf = fh.read(length)
            if fast_hw is not None and PILImage is not None:
                with PILImage.open(io.BytesIO(buf)) as im:
                    im_rgb = im.convert("RGB")
                    if im_rgb.size != (fast_hw[1], fast_hw[0]):
                        im_rgb = im_rgb.resize((fast_hw[1], fast_hw[0]), resample=fast_resample)
                    return np.array(im_rgb, dtype=np.uint8, copy=True), cap
            return decode_jpeg_bytes_rgb(buf), cap
        p = Path(rec["image"])
        if not p.is_absolute():
            p = img_root / p
        if fast_hw is not None and PILImage is not None:
            with PILImage.open(p) as im:
                im_rgb = im.convert("RGB")
                if im_rgb.size != (fast_hw[1], fast_hw[0]):
                    im_rgb = im_rgb.resize((fast_hw[1], fast_hw[0]), resample=fast_resample)
                return np.array(im_rgb, dtype=np.uint8, copy=True), cap
        return load_image_rgb_array(p), cap

    pool = ThreadPoolExecutor(max_workers=max(1, int(num_workers))) if num_workers > 1 else None
    prefetch_pool = ThreadPoolExecutor(max_workers=1) if num_workers > 1 else None

    def _load_batch(b_start: int, b_end: int) -> tuple[list[np.ndarray], list[str]]:
        idxs = range(b_start, b_end)
        loaded = list(pool.map(_load_one, idxs)) if pool is not None else [_load_one(i) for i in idxs]
        return [x[0] for x in loaded], [x[1] for x in loaded]

    ranges = [(s, min(total_rows, s + batch_size)) for s in range(start_row, total_rows, batch_size)]
    try:
        next_fut = (
            prefetch_pool.submit(_load_batch, ranges[0][0], ranges[0][1])
            if (prefetch_pool is not None and ranges)
            else None
        )
        for idx_b, (batch_start, batch_end) in enumerate(ranges):
            if next_fut is not None:
                rgbs, caps = next_fut.result()
                if idx_b + 1 < len(ranges):
                    ns, ne = ranges[idx_b + 1]
                    next_fut = prefetch_pool.submit(_load_batch, ns, ne)
                else:
                    next_fut = None
            else:
                rgbs, caps = _load_batch(batch_start, batch_end)

            t_img, t_txt = teacher.encode(rgbs, caps)
            img_mm[batch_start:batch_end] = t_img.cpu().to(torch.float16).numpy()
            txt_mm[batch_start:batch_end] = t_txt.cpu().to(torch.float16).numpy()

            processed_now += batch_end - batch_start
            if (batch_end - last_flush) >= flush_every or batch_end == total_rows:
                img_mm.flush()
                txt_mm.flush()
                _write_meta(batch_end)
                last_flush = batch_end
                if verbose:
                    dt = max(time.perf_counter() - t0, 1e-6)
                    rate = processed_now / dt
                    rem_min = ((total_rows - batch_end) / max(rate, 1e-3)) / 60.0
                    print(
                        f"  [TeacherCache] {batch_end:7,}/{total_rows:,} "
                        f"({100.0 * batch_end / max(total_rows, 1):5.1f}%) | "
                        f"{rate:5.1f} pairs/s | ETA {rem_min:5.1f} min",
                        flush=True,
                    )
    except KeyboardInterrupt:
        img_mm.flush()
        txt_mm.flush()
        _write_meta(last_flush)
        if verbose:
            print(f"\n[TeacherCache] Paused safely at {last_flush:,}/{total_rows:,} rows.", flush=True)
        raise
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=False)
        if pool is not None:
            pool.shutdown(wait=False)
        for fh in all_handles:
            try:
                fh.close()
            except Exception:
                pass

    return cache_dir
