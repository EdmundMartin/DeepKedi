"""Unit & ROCm GPU tests for YaRN / Linear / NTK RoPE context extension and GGUF metadata."""

from __future__ import annotations

import json
import math
from pathlib import Path

import gguf
import pytest
import torch

from deepkedi.config import ModelConfig
from deepkedi.models import DeepKediForCausalLM, build_arch_config
from deepkedi.models.attention import GQAAttention, MLAAttention
from deepkedi.models.layers import RotaryEmbedding, yarn_find_correction_range, yarn_get_mscale
from deepkedi.scripts.export_gguf import export_to_gguf
from deepkedi.tokenizer import DeepKediTokenizer, train_deepkedi_bpe
from deepkedi.train.rocm_utils import load_checkpoint, save_checkpoint


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_yarn_math_identity_and_frequency_ramp() -> None:
    # 1. Exact identity when factor <= 1.0
    base_rope = RotaryEmbedding(dim=32, max_seq_len=2048, base=100000.0, scaling_type="none")
    yarn_id = RotaryEmbedding(
        dim=32, max_seq_len=2048, base=100000.0, scaling_type="yarn", scaling_factor=1.0
    )
    assert torch.allclose(base_rope.inv_freq, yarn_id.inv_freq, atol=1e-7)
    assert yarn_id.cos_sin_scale == 1.0
    assert yarn_id.attn_softmax_mul == 1.0
    c0, s0 = base_rope(64)
    c1, s1 = yarn_id(64)
    assert torch.allclose(c0, c1, atol=1e-7)
    assert torch.allclose(s0, s1, atol=1e-7)

    # 2. YaRN NTK-by-parts ramp at factor=4.0 (2048 -> 8192)
    yarn_4x = RotaryEmbedding(
        dim=32,
        max_seq_len=8192,
        base=100000.0,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_seq_len=2048,
        beta_fast=32.0,
        beta_slow=1.0,
        mscale=1.0,
        mscale_all_dim=1.0,
    )
    low, high = yarn_find_correction_range(32.0, 1.0, 32, 100000.0, 2048)
    assert 0 <= low < high < 32
    # Highest frequency dim stays unscaled (extrapolation)
    assert torch.isclose(yarn_4x.inv_freq[0], base_rope.inv_freq[0], atol=1e-7)
    # Lowest frequency dim is scaled by 1 / factor (interpolation)
    assert torch.isclose(yarn_4x.inv_freq[-1], base_rope.inv_freq[-1] / 4.0, rtol=1e-5)
    # Monotonically decreasing frequencies
    assert (yarn_4x.inv_freq[:-1] >= yarn_4x.inv_freq[1:]).all()
    # DeepSeek-V3 mscale_all_dim=1.0 -> cos_sin_scale == 1.0 and softmax multiplier == mscale^2
    expected_m = 0.1 * math.log(4.0) + 1.0
    assert math.isclose(yarn_get_mscale(4.0, 1.0), expected_m, rel_tol=1e-6)
    assert math.isclose(yarn_4x.cos_sin_scale, 1.0, rel_tol=1e-6)
    assert math.isclose(yarn_4x.attn_softmax_mul, expected_m * expected_m, rel_tol=1e-6)

    # 3. Standard Peng et al. YaRN (mscale_all_dim=0.0) applies mscale directly to cos/sin
    yarn_std = RotaryEmbedding(
        dim=32,
        max_seq_len=8192,
        base=100000.0,
        scaling_type="yarn",
        scaling_factor=4.0,
        original_max_seq_len=2048,
        mscale=1.0,
        mscale_all_dim=0.0,
    )
    assert math.isclose(yarn_std.cos_sin_scale, expected_m, rel_tol=1e-6)
    assert yarn_std.attn_softmax_mul == 1.0

    # 4. Linear & NTK scaling modes
    lin = RotaryEmbedding(dim=32, max_seq_len=8192, base=100000.0, scaling_type="linear", scaling_factor=4.0)
    assert torch.allclose(lin.inv_freq, base_rope.inv_freq / 4.0, rtol=1e-6)
    ntk = RotaryEmbedding(dim=32, max_seq_len=8192, base=100000.0, scaling_type="ntk", scaling_factor=4.0)
    assert ntk.inv_freq[-1] < base_rope.inv_freq[-1]
    assert torch.isclose(ntk.inv_freq[0], base_rope.inv_freq[0], atol=1e-7)


@pytest.mark.parametrize("arch", ["mla", "dense", "looped_mla"])
def test_yarn_zero_regression_and_extended_context_kv_parity(arch: str) -> None:
    cfg = build_arch_config(arch, scale="tiny", vocab_size=256, max_seq_len=64, num_loops=2)
    cfg.attention.rope_theta = 100000.0
    model = DeepKediForCausalLM(cfg).to(DEVICE)
    model.eval()

    x_short = torch.randint(0, 256, (1, 32), device=DEVICE)
    with torch.no_grad():
        base_logits = model(x_short).logits.clone()

    # Enabling YaRN with factor=1.0 must produce bit-close identical logits
    model.enable_yarn(max_seq_len=64, factor=1.0, original_max_seq_len=64)
    with torch.no_grad():
        id_logits = model(x_short).logits
    assert (base_logits - id_logits).abs().max().item() < 1e-5

    # Extend 4x beyond original training context: 64 -> 256 without modifying weights
    w_before = model.embed_tokens.weight.detach().clone()
    model.enable_yarn(max_seq_len=256, factor=4.0, original_max_seq_len=64)
    assert torch.equal(model.embed_tokens.weight, w_before)
    assert model.cfg.max_seq_len == 256
    assert model.cfg.attention.rope_scaling_type == "yarn"
    assert model.cfg.attention.rope_scaling_factor == 4.0
    assert model.cfg.attention.rope_original_max_seq_len == 64

    # Verify softmax_scale is populated on every MLA / GQA layer
    attn_mods = [m for m in model.modules() if isinstance(m, (MLAAttention, GQAAttention))]
    assert len(attn_mods) > 0
    for m in attn_mods:
        assert m.softmax_scale is not None

    # Forward + backward pass at extended length 192 (> original 64!)
    model.train()
    x_long = torch.randint(0, 256, (1, 192), device=DEVICE)
    out = model(x_long, labels=x_long)
    assert out.logits.shape == (1, 192, 256)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert torch.isfinite(model.embed_tokens.weight.grad).all()

    # KV-cache decode parity well beyond original context length (pos 140 > 64)
    model.eval()
    prompt = torch.randint(0, 256, (1, 140), device=DEVICE)
    with torch.no_grad():
        full_last = model(prompt, use_cache=False).logits[:, -1, :]
        prefill = model(prompt[:, :-1], use_cache=True)
        step_last = model(prompt[:, -1:], past_key_values=prefill.past_key_values, use_cache=True).logits[:, -1, :]
        diff = (full_last - step_last).abs().max().item()
    assert diff < 1e-2, f"YaRN KV-cache parity mismatch on {arch}: max abs diff={diff}"

    # Generation past original max_seq_len=64 works seamlessly
    gen = model.generate(prompt[:, :70], max_new_tokens=8, temperature=0.0, repetition_penalty=1.15)
    assert gen.shape == (1, 78)


def test_backwards_compat_legacy_config_and_yarn_gguf_export(tmp_path: Path) -> None:
    # 1. Verify legacy config.json (without any YaRN keys) loads cleanly and upgrades via enable_yarn
    cfg = build_arch_config("moe", scale="tiny", vocab_size=512, max_seq_len=64)
    cfg.attention.attn_type = "mla"
    cfg.attention.rope_theta = 100000.0
    model = DeepKediForCausalLM(cfg)
    ckpt_dir = tmp_path / "legacy_ckpt"
    save_checkpoint(model, ckpt_dir)

    cfg_path = ckpt_dir / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    for k in list(raw["attention"].keys()):
        if "scaling" in k or "yarn" in k or "original_max" in k:
            raw["attention"].pop(k)
    cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    reloaded = load_checkpoint(ckpt_dir, device="cpu")
    assert reloaded.cfg.attention.rope_scaling_type == "none"
    assert reloaded.cfg.attention.rope_scaling_factor == 1.0

    # Enable YaRN 4x (64 -> 256), save, and export to GGUF (deepseek2)
    reloaded.enable_yarn(max_seq_len=256, factor=4.0, original_max_seq_len=64)
    yarn_ckpt = tmp_path / "yarn_ckpt"
    save_checkpoint(reloaded, yarn_ckpt)

    tok_dir = tmp_path / "tok"
    train_deepkedi_bpe(
        ["def binary_search(arr, target): return 0\n" * 8, "Photosynthesis converts sunlight.\n" * 8],
        vocab_size=512,
        output_dir=tok_dir,
    )
    tok = DeepKediTokenizer.from_pretrained(tok_dir)
    assert tok.vocab_size <= 512

    gguf_path = tmp_path / "deepkedi_yarn.gguf"
    export_to_gguf(yarn_ckpt, tok_dir, gguf_path, out_type="f16")

    reader = gguf.GGUFReader(str(gguf_path))
    fields = reader.fields
    assert "deepseek2.rope.scaling.type" in fields
    assert bytes(fields["deepseek2.rope.scaling.type"].parts[-1]).decode("utf-8") == "yarn"
    assert math.isclose(float(fields["deepseek2.rope.scaling.factor"].parts[-1][0]), 4.0, rel_tol=1e-5)
    assert int(fields["deepseek2.rope.scaling.original_context_length"].parts[-1][0]) == 64
    assert math.isclose(float(fields["deepseek2.rope.scaling.yarn_log_multiplier"].parts[-1][0]), 0.1, rel_tol=1e-5)
    assert math.isclose(float(fields["deepseek2.rope.scaling.yarn_beta_fast"].parts[-1][0]), 32.0, rel_tol=1e-5)
    assert math.isclose(float(fields["deepseek2.rope.scaling.yarn_beta_slow"].parts[-1][0]), 1.0, rel_tol=1e-5)
    assert int(fields["deepseek2.context_length"].parts[-1][0]) == 256
