"""Tests for RunPod $20 flagship presets, budget calculator, and ShardedMemmapDataset."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from deepkedi.data import ShardedMemmapDataset
from deepkedi.models import FLAGSHIP_PRESETS, build_flagship_config, estimate_runpod_plan


def test_flagship_presets_and_budget_planner() -> None:
    for preset in FLAGSHIP_PRESETS:
        cfg = build_flagship_config(preset)
        assert cfg.vocab_size == 32768
        assert cfg.max_seq_len == 2048

    plan_216m = estimate_runpod_plan("deepkedi-216m-a98m-mla-moe", "H100_SXM", total_budget_usd=20.0)
    plan_404m = estimate_runpod_plan("deepkedi-404m-a149m-mla-moe", "H100_SXM", total_budget_usd=20.0)
    plan_h100 = estimate_runpod_plan("deepkedi-1b-a215m-mla-moe", "H100_SXM", total_budget_usd=20.0)
    plan_flash = estimate_runpod_plan("deepkedi-1b-a240m-flash", "H100_SXM", total_budget_usd=20.0)
    assert 200.0 <= plan_216m["total_params_M"] <= 230.0
    assert 90.0 <= plan_216m["active_params_M"] <= 105.0
    assert plan_216m["pretrain_tokens_B"] >= 11.5
    assert plan_216m["tokens_per_total_param"] >= 50.0
    assert 360.0 <= plan_404m["total_params_M"] <= 430.0
    assert 860.0 <= plan_h100["total_params_M"] <= 1100.0
    assert plan_flash["kv_bytes_per_tok"] < plan_h100["kv_bytes_per_tok"]


def test_sharded_memmap_dataset(tmp_path: Path) -> None:
    a = np.arange(0, 512, dtype=np.uint16)
    b = np.arange(512, 1280, dtype=np.uint16)
    p1 = tmp_path / "train_000.bin"
    p2 = tmp_path / "train_001.bin"
    a.tofile(p1)
    b.tofile(p2)

    ds = ShardedMemmapDataset([p1, p2], seq_len=128, dtype="uint16")
    # 512//128 -> (512-128)//128 = 3, (768-128)//128 = 5 -> 8 samples
    assert len(ds) == 8
    x0, y0 = ds[0]
    assert x0.shape == (128,) and y0.shape == (128,)
    assert int(x0[0].item()) == 0
    x3, _ = ds[3]
    assert int(x3[0].item()) == 512
