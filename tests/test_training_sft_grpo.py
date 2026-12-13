"""Tests for ROCm pretraining (Muon+AdamW), checkpointing, SFT, GRPO RL, and scaling-law fitting."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from deepkedi.config import TrainConfig
from deepkedi.data import (
    MemmapLMDataset,
    generate_grpo_math_tool_prompts,
    generate_tool_sft_dataset,
)
from deepkedi.eval import fit_power_law
from deepkedi.models import DeepKediForCausalLM, build_arch_config
from deepkedi.tokenizer import train_deepkedi_bpe
from deepkedi.train import GRPOConfig, GRPOTrainer, run_pretrain, run_sft
from deepkedi.train.rocm_utils import load_checkpoint


def test_pretrain_muon_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    vocab_size = 256
    # Create tiny deterministic binary shard
    rng = np.random.default_rng(0)
    pattern = np.tile(np.arange(16, 48, dtype=np.uint16), 256)
    (tmp_path / "train.bin").write_bytes(pattern.tobytes())
    (tmp_path / "val.bin").write_bytes(pattern[:2048].tobytes())

    train_ds = MemmapLMDataset(tmp_path / "train.bin", seq_len=64, dtype="uint16")
    val_ds = MemmapLMDataset(tmp_path / "val.bin", seq_len=64, dtype="uint16")

    cfg = build_arch_config("looped_dense", scale="tiny", vocab_size=vocab_size, max_seq_len=64, num_loops=3)
    model = DeepKediForCausalLM(cfg)
    tcfg = TrainConfig(
        run_name="smoke_looped",
        output_dir=str(tmp_path / "runs"),
        seq_len=64,
        micro_batch_size=4,
        grad_accum_steps=1,
        max_steps=12,
        optimizer="muon_adamw",
        learning_rate=2e-3,
        muon_lr=2e-2,
        warmup_steps=2,
        eval_interval=6,
        eval_steps=4,
        log_interval=6,
    )
    res = run_pretrain(model, train_ds, val_ds, tcfg, save_final=True, verbose=False)
    assert res.final_val_loss < res.history[0]["val_loss"], "Loss must decrease on repeating pattern"
    assert res.checkpoint_dir is not None

    # Reload checkpoint and verify exact weight equality
    reloaded = load_checkpoint(res.checkpoint_dir, device="cpu")
    model_cpu = model.cpu().eval()
    reloaded.eval()
    x = torch.randint(0, vocab_size, (1, 16))
    with torch.no_grad():
        diff = (model_cpu(x).logits - reloaded(x).logits).abs().max().item()
    assert diff < 1e-5


def test_sft_and_grpo_rl_smoke(tmp_path: Path) -> None:
    sft_data = generate_tool_sft_dataset(n_samples=24, seed=1)
    # Train tiny BPE tokenizer directly on the rendered SFT corpus (including tool schemas)
    import json
    from deepkedi.data import TOOL_DEFINITIONS

    tools_text = json.dumps([t.to_dict() for t in TOOL_DEFINITIONS])
    corpus = [tools_text] * 10 + [
        m.content + " " + (m.thinking or "")
        for ex in sft_data
        for m in ex["messages"]
    ]
    tok = train_deepkedi_bpe(corpus, tmp_path / "tok", vocab_size=600, min_frequency=1)

    cfg = build_arch_config("looped_dense", scale="tiny", vocab_size=tok.vocab_size, max_seq_len=512, num_loops=2)
    model = DeepKediForCausalLM(cfg)

    sft_res = run_sft(
        model,
        tok,
        sft_data,
        output_dir=tmp_path / "sft",
        epochs=2,
        batch_size=4,
        grad_accum_steps=1,
        lr=2e-3,
        max_length=512,
        verbose=False,
    )
    assert sft_res.final_loss < sft_res.initial_loss

    prompts = generate_grpo_math_tool_prompts(n_samples=6, seed=2)
    grpo_cfg = GRPOConfig(
        steps=2,
        prompts_per_step=1,
        group_size=2,
        max_new_tokens=24,
        lr=1e-4,
    )
    trainer = GRPOTrainer(model, tok, grpo_cfg)
    grpo_res = trainer.train(prompts, output_dir=tmp_path / "grpo", verbose=False)
    assert len(grpo_res["history"]) == 2
    assert Path(grpo_res["checkpoint_dir"]).exists()


def test_power_law_fitter() -> None:
    xs = [1e14, 4e14, 1.6e15, 6.4e15]
    # True curve: 1.8 + 45.0 * x^(-0.09)
    ys = [1.8 + 45.0 * (x ** -0.09) for x in xs]
    fit = fit_power_law(xs, ys, x_name="flops")
    assert fit.r_squared > 0.999
    assert abs(fit.predict(1e16) - (1.8 + 45.0 * (1e16 ** -0.09))) < 0.05
