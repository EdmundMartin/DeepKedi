"""Unit tests for MoE routing health: first_k_dense_replace, sigmoid-safe z-loss, and GGUF export."""

from __future__ import annotations

from pathlib import Path

import gguf
import torch

from deepkedi.models import DeepKediForCausalLM, build_arch_config
from deepkedi.models.layers import SwiGLU
from deepkedi.models.moe import DeepSeekMoE
from deepkedi.scripts.export_gguf import export_to_gguf
from deepkedi.tokenizer import train_deepkedi_bpe
from deepkedi.train.optimizer import build_optimizer
from deepkedi.train.rocm_utils import save_checkpoint, seed_everything


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_first_k_dense_replace_and_zero_dead_experts() -> None:
    seed_everything(7)
    cfg = build_arch_config("moe", scale="tiny", vocab_size=256, max_seq_len=64)
    cfg.n_layers = 4
    cfg.attention.attn_type = "mla"
    cfg.moe.first_k_dense_replace = 2
    cfg.moe.router_z_loss_coef = 1e-3
    cfg.moe.aux_load_balance_coef = 1e-4
    cfg.moe.bias_update_speed = 1e-3

    model = DeepKediForCausalLM(cfg).to(DEVICE)
    # Layers 0 and 1 must be Dense SwiGLU; layers 2 and 3 must be DeepSeekMoE
    assert isinstance(model.core[0].ffn, SwiGLU)
    assert isinstance(model.core[1].ffn, SwiGLU)
    assert isinstance(model.core[2].ffn, DeepSeekMoE)
    assert isinstance(model.core[3].ffn, DeepSeekMoE)

    opt = build_optimizer(model, optimizer_name="muon_adamw", lr=8e-4, muon_lr=1.5e-3)
    model.train()
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        x = torch.randint(0, 256, (4, 32), device=DEVICE)
        out = model(x, labels=x)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Verify 0 dead experts and bounded router logits (no -30 sigmoid saturation)
    model.eval()
    moes = [m for m in model.modules() if isinstance(m, DeepSeekMoE)]
    assert len(moes) == 2
    counts = [torch.zeros(m.num_routed_experts, dtype=torch.long) for m in moes]
    logit_mins = [1e9, 1e9]
    hooks = []
    for i, moe in enumerate(moes):
        def _mk(idx: int):
            def _hk(mod, inp, _out):
                lg = mod.router(inp[0].reshape(-1, inp[0].shape[-1])).float()
                logit_mins[idx] = min(logit_mins[idx], float(lg.min().item()))
                s = torch.sigmoid(lg) + mod.expert_bias.float()
                _, tk = torch.topk(s, k=mod.top_k, dim=-1)
                counts[idx].add_(torch.bincount(tk.reshape(-1), minlength=mod.num_routed_experts).cpu())
            return _hk
        hooks.append(moe.register_forward_hook(_mk(i)))

    with torch.no_grad():
        x_eval = torch.randint(0, 256, (8, 64), device=DEVICE)
        _ = model(x_eval)
    for h in hooks:
        h.remove()

    for idx, c in enumerate(counts):
        assert int((c == 0).sum().item()) == 0, f"Dead expert found in MoE layer {idx}: {c.tolist()}"
        assert logit_mins[idx] > -5.0, f"Router logit collapsed in MoE layer {idx}: min={logit_mins[idx]}"


def test_first_k_dense_replace_gguf_export(tmp_path: Path) -> None:
    cfg = build_arch_config("moe", scale="tiny", vocab_size=512, max_seq_len=64)
    cfg.n_layers = 4
    cfg.attention.attn_type = "mla"
    cfg.moe.first_k_dense_replace = 2
    model = DeepKediForCausalLM(cfg)

    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(model, ckpt_dir)

    tok_dir = tmp_path / "tok"
    train_deepkedi_bpe(["hello deepkedi world\n" * 16], vocab_size=512, output_dir=tok_dir)

    gguf_path = tmp_path / "dense_prelude_moe.gguf"
    export_to_gguf(ckpt_dir, tok_dir, gguf_path, out_type="f16")

    reader = gguf.GGUFReader(str(gguf_path))
    assert int(reader.fields["deepseek2.leading_dense_block_count"].parts[-1][0]) == 2
    assert int(reader.fields["deepseek2.attention.q_lora_rank"].parts[-1][0]) == 0
    assert int(reader.fields["deepseek2.attention.head_count_kv"].parts[-1][0]) == 1
    assert int(reader.fields["deepseek2.attention.key_length"].parts[-1][0]) == (
        cfg.attention.kv_lora_rank + cfg.attention.rope_head_dim
    )
    assert int(reader.fields["deepseek2.attention.value_length"].parts[-1][0]) == cfg.attention.kv_lora_rank
    tensor_names = {t.name for t in reader.tensors}
    # Layers 0 & 1 are dense FFN tensors; layers 2 & 3 are MoE tensors
    assert "blk.0.ffn_gate.weight" in tensor_names
    assert "blk.1.ffn_gate.weight" in tensor_names
    assert "blk.0.ffn_gate_exps.weight" not in tensor_names
    assert "blk.2.ffn_gate_exps.weight" in tensor_names
    assert "blk.3.ffn_gate_exps.weight" in tensor_names
