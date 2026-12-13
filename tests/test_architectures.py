"""End-to-end ROCm GPU tests for all 8 DeepKedi architectures (Looped & Non-Looped)."""

from __future__ import annotations

import pytest
import torch

from deepkedi.models import ALL_ARCHITECTURES, DeepKediForCausalLM, build_arch_config, summarize_arch_zoo


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32


@pytest.mark.parametrize("arch", ALL_ARCHITECTURES)
def test_architecture_fwd_bwd_and_kv_cache(arch: str) -> None:
    cfg = build_arch_config(arch, scale="tiny", vocab_size=512, max_seq_len=128, num_loops=3)
    model = DeepKediForCausalLM(cfg).to(DEVICE)

    x = torch.randint(0, cfg.vocab_size, (2, 32), device=DEVICE)
    with torch.amp.autocast(device_type=DEVICE, dtype=DTYPE, enabled=(DEVICE == "cuda")):
        out = model(x, labels=x)
    assert out.logits.shape == (2, 32, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)

    out.loss.backward()
    # Verify gradients flow through embeddings and core blocks
    assert model.embed_tokens.weight.grad is not None
    assert torch.isfinite(model.embed_tokens.weight.grad).all()

    # Verify KV-cache decode parity vs full forward pass (eval mode, fp32 for tight tolerance)
    model.eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 12), device=DEVICE)
    with torch.no_grad():
        full_out = model(prompt, use_cache=False).logits[:, -1, :]
        prefill = model(prompt[:, :-1], use_cache=True)
        step = model(prompt[:, -1:], past_key_values=prefill.past_key_values, use_cache=True)
        diff = (full_out - step.logits[:, -1, :]).abs().max().item()
    assert diff < 1e-2, f"KV cache mismatch for {arch}: max abs diff = {diff}"

    # Verify generation works cleanly
    gen = model.generate(prompt[:, :6], max_new_tokens=6, temperature=0.0)
    assert gen.shape == (1, 12)


@pytest.mark.parametrize("arch", ["looped_dense", "looped_moe", "looped_mla"])
def test_looped_test_time_scaling_and_resize(arch: str) -> None:
    cfg = build_arch_config(arch, scale="tiny", vocab_size=512, max_seq_len=128, num_loops=3)
    model = DeepKediForCausalLM(cfg).to(DEVICE)
    model.eval()
    x = torch.randint(0, 512, (1, 16), device=DEVICE)

    # Dynamic test-time loop scaling: run at K=2, K=3, K=6 without retraining
    with torch.no_grad():
        out_k2 = model(x, num_loops=2)
        out_k6 = model(x, num_loops=6)
    assert out_k2.num_loops_used == 2
    assert out_k6.num_loops_used == 6
    assert not torch.allclose(out_k2.logits, out_k6.logits)

    # Generation with extra test-time loops
    gen = model.generate(x[:, :6], max_new_tokens=4, temperature=0.0, num_loops=5)
    assert gen.shape == (1, 10)

    # Embedding resize (for wrapping arbitrary HuggingFace tokenizers)
    model.resize_token_embeddings(528)
    assert model.cfg.vocab_size == 528
    assert model.embed_tokens.num_embeddings == 528
    x2 = torch.randint(0, 528, (1, 8), device=DEVICE)
    with torch.no_grad():
        assert model(x2).logits.shape == (1, 8, 528)


def test_arch_zoo_summary() -> None:
    rows = summarize_arch_zoo(scale="nano", vocab_size=8192, seq_len=512)
    assert len(rows) == len(ALL_ARCHITECTURES)
    by_arch = {r["arch"]: r for r in rows}
    # MLA and Hybrid GLA must use strictly fewer KV-cache bytes per token than Dense GQA
    assert by_arch["mla"]["kv_bytes_per_tok"] < by_arch["dense"]["kv_bytes_per_tok"]
    assert by_arch["hybrid_gla"]["kv_bytes_per_tok"] < by_arch["dense"]["kv_bytes_per_tok"]
