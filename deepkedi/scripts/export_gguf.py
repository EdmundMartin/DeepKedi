"""Export DeepKedi MLA-MoE (``deepseek2``) or Dense (``llama``) checkpoints to GGUF for LM Studio & llama.cpp.

Supports:
  - ``mla_moe`` (e.g., ``deepkedi-216m-a98m-mla-moe``, ``404m``, ``1b``) -> ``deepseek2`` GGUF architecture
    (MLA latent KV + decoupled RoPE with exact NeoX->interleaved row permutation + shared & routed
    SwiGLU experts + DeepSeek-V3 aux-free dynamic bias ``exp_probs_b`` + sigmoid gating!).
  - ``dense`` (GQA + RoPE + SwiGLU) -> ``llama`` GGUF architecture.
  - Embeds the full DeepKedi BPE vocabulary, merges, special token IDs, and Jinja chat template
    (with System Prompts, ``<|tools|>``, ``<|think|>``, ``<|tool_call|>``, ``<|tool_response|>``)
    directly inside the GGUF header so LM Studio / llama.cpp work out of the box!
  - Output precision: ``f16``, ``bf16``, or ``q8_0`` (native quantization via ``gguf.quants``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gguf
import numpy as np
import torch

from deepkedi.config import ModelConfig
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.rocm_utils import load_checkpoint


DEEPKEDI_JINJA_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def _neox_to_interleaved_perm(rope_dim: int) -> torch.Tensor:
    """Bijection mapping half-split (NeoX) RoPE rows to interleaved RoPE rows used by llama.cpp deepseek2."""
    half = rope_dim // 2
    idx = torch.empty(rope_dim, dtype=torch.long)
    idx[0::2] = torch.arange(0, half)
    idx[1::2] = torch.arange(half, rope_dim)
    return idx


_QUANT_TYPE_MAP: dict[str, gguf.GGMLQuantizationType] = {
    "bf16": gguf.GGMLQuantizationType.BF16,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
    "q5_0": gguf.GGMLQuantizationType.Q5_0,
    "q4_0": gguf.GGMLQuantizationType.Q4_0,
    "q4_1": gguf.GGMLQuantizationType.Q4_1,
}


def _quantize_or_cast(arr: np.ndarray, out_type: str, is_1d_or_small: bool = False) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
    if is_1d_or_small or arr.ndim == 1:
        return arr.astype(np.float32), gguf.GGMLQuantizationType.F32
    if out_type == "f32":
        return arr.astype(np.float32), gguf.GGMLQuantizationType.F32
    if out_type == "bf16":
        q = gguf.quants.quantize(arr.astype(np.float32), gguf.GGMLQuantizationType.BF16)
        return q, gguf.GGMLQuantizationType.BF16
    if out_type in _QUANT_TYPE_MAP and arr.shape[-1] % 32 == 0:
        qt = _QUANT_TYPE_MAP[out_type]
        q = gguf.quants.quantize(arr.astype(np.float32), qt)
        return q, qt
    return arr.astype(np.float16), gguf.GGMLQuantizationType.F16


def _add_tokenizer_metadata(writer: gguf.GGUFWriter, tokenizer_dir: Path, tok: DeepKediTokenizer) -> None:
    raw_json_path = tokenizer_dir / "tokenizer.json"
    if not raw_json_path.exists():
        raise FileNotFoundError(f"Expected tokenizer.json in {tokenizer_dir} for GGUF export")
    raw = json.loads(raw_json_path.read_text(encoding="utf-8"))

    # Build ordered vocab list [0 .. vocab_size-1]
    model_vocab: dict[str, int] = raw["model"]["vocab"]
    added_tokens: list[dict] = raw.get("added_tokens", [])
    id_to_tok: dict[int, str] = {int(v): k for k, v in model_vocab.items()}
    special_ids: set[int] = set()
    for at in added_tokens:
        tid = int(at["id"])
        id_to_tok[tid] = at["content"]
        if at.get("special", False):
            special_ids.add(tid)

    # True boundary/control tokens stay CONTROL (hidden on decode); inline semantic
    # tags (<|think|>, <|tools|>, <|tool_call|>, <|tool_response|>) use USER_DEFINED so
    # llama.cpp/wllama parse them atomically on input AND keep them visible in output.
    boundary_tokens = {"<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|im_start|>", "<|im_end|>"}
    vocab_size = max(id_to_tok.keys()) + 1
    tokens = [id_to_tok.get(i, f"<|unused_{i}|>") for i in range(vocab_size)]
    tok_types = [
        (
            gguf.TokenType.CONTROL
            if tokens[i] in boundary_tokens
            else (gguf.TokenType.USER_DEFINED if i in special_ids else gguf.TokenType.NORMAL)
        )
        for i in range(vocab_size)
    ]

    merges_raw = raw["model"].get("merges", [])
    merges = [
        (" ".join(m) if isinstance(m, list) else str(m)) for m in merges_raw
    ]

    writer.add_tokenizer_model("gpt2")
    # DEEPKEDI_SPLIT_PATTERN matches llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN2 byte-for-byte
    # (including single-digit \p{N} splitting).
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(tokens)
    writer.add_token_types(tok_types)
    if merges:
        writer.add_token_merges(merges)
    writer.add_bos_token_id(tok.bos_id)
    writer.add_eos_token_id(tok.eos_id)
    writer.add_pad_token_id(tok.pad_id)
    writer.add_eot_token_id(tok.im_end_id)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)
    writer.add_chat_template(DEEPKEDI_JINJA_CHAT_TEMPLATE)


def export_to_gguf(
    checkpoint_dir: str | Path,
    tokenizer_dir: str | Path,
    output_path: str | Path,
    out_type: str = "f16",
    model_name: str | None = None,
) -> Path:
    """Export a DeepKedi ``mla_moe`` (deepseek2) or ``dense`` (llama) checkpoint to GGUF."""
    ckpt_dir = Path(checkpoint_dir)
    tok_dir = Path(tokenizer_dir)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_checkpoint(ckpt_dir, device="cpu")
    model.eval()
    cfg: ModelConfig = model.cfg
    tok = DeepKediTokenizer.from_pretrained(tok_dir)

    if cfg.loop.enabled:
        raise ValueError(
            "Looped architectures are not yet supported natively by llama.cpp GGUF; "
            "use non-looped MLA-MoE (e.g. deepkedi-216m-a98m-mla-moe) or Dense for GGUF export."
        )

    is_mla_moe = (cfg.attention.attn_type == "mla") and (cfg.ffn_type == "moe")
    is_dense = (cfg.attention.attn_type == "gqa") and (cfg.ffn_type == "swiglu")
    if not (is_mla_moe or is_dense):
        raise ValueError(
            f"GGUF export currently supports 'mla_moe' (deepseek2) and 'dense' (llama); "
            f"got attn={cfg.attention.attn_type}, ffn={cfg.ffn_type}."
        )

    arch_str = "deepseek2" if is_mla_moe else "llama"
    writer = gguf.GGUFWriter(str(out_path), arch=arch_str)
    writer.add_name(model_name or cfg.name)
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(cfg.n_layers)
    writer.add_feed_forward_length(cfg.intermediate_size)
    writer.add_head_count(cfg.attention.n_heads)
    # In llama.cpp deepseek2, MLA converts into MQA (head_count_kv = 1) with key_length = kv_lora_rank + rope_dim
    writer.add_head_count_kv(1 if is_mla_moe else cfg.attention.n_kv_heads)
    writer.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    writer.add_rope_freq_base(cfg.attention.rope_theta)
    if cfg.attention.rope_scaling_type != "none" and cfg.attention.rope_scaling_factor > 1.0:
        orig_ctx = int(cfg.attention.rope_original_max_seq_len or cfg.max_seq_len)
        if cfg.attention.rope_scaling_type == "yarn":
            writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
            writer.add_rope_scaling_factor(float(cfg.attention.rope_scaling_factor))
            writer.add_rope_scaling_orig_ctx_len(orig_ctx)
            writer.add_rope_scaling_yarn_beta_fast(float(cfg.attention.yarn_beta_fast))
            writer.add_rope_scaling_yarn_beta_slow(float(cfg.attention.yarn_beta_slow))
            if cfg.attention.yarn_mscale_all_dim > 0.0:
                writer.add_rope_scaling_yarn_log_mul(0.1 * float(cfg.attention.yarn_mscale_all_dim))
        elif cfg.attention.rope_scaling_type == "linear":
            writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
            writer.add_rope_scaling_factor(float(cfg.attention.rope_scaling_factor))
            writer.add_rope_scaling_orig_ctx_len(orig_ctx)
    if cfg.logit_softcap > 0.0:
        writer.add_final_logit_softcapping(cfg.logit_softcap)

    if is_mla_moe:
        nope_dim = max(cfg.attention.head_dim - cfg.attention.rope_head_dim, 16)
        writer.add_key_length(cfg.attention.kv_lora_rank + cfg.attention.rope_head_dim)
        writer.add_value_length(cfg.attention.kv_lora_rank)
        writer.add_key_length_mla(nope_dim + cfg.attention.rope_head_dim)
        writer.add_value_length_mla(cfg.attention.v_head_dim)
        writer.add_q_lora_rank(cfg.attention.q_lora_rank)
        writer.add_kv_lora_rank(cfg.attention.kv_lora_rank)
        writer.add_rope_dimension_count(cfg.attention.rope_head_dim)
        writer.add_leading_dense_block_count(cfg.moe.first_k_dense_replace)
        writer.add_expert_count(cfg.moe.num_routed_experts)
        writer.add_expert_used_count(cfg.moe.top_k)
        writer.add_expert_shared_count(cfg.moe.num_shared_experts)
        writer.add_expert_feed_forward_length(
            cfg.moe.expert_intermediate_size or (cfg.intermediate_size // 3)
        )
        writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        writer.add_expert_weights_norm(True)
        writer.add_expert_weights_scale(1.0)
    else:
        writer.add_key_length(cfg.attention.head_dim)
        writer.add_value_length(cfg.attention.head_dim)
        writer.add_rope_dimension_count(cfg.attention.head_dim)

    _add_tokenizer_metadata(writer, tok_dir, tok)

    def _add(name: str, tensor: torch.Tensor, force_f32: bool = False) -> None:
        arr = tensor.detach().cpu().float().numpy()
        data, qtype = _quantize_or_cast(arr, out_type, is_1d_or_small=force_f32)
        writer.add_tensor(name, data, raw_dtype=qtype)

    # Embeddings & final norm / output head
    _add("token_embd.weight", model.embed_tokens.weight)
    _add("output_norm.weight", model.final_norm.weight, force_f32=True)
    if not cfg.tie_word_embeddings:
        _add("output.weight", model.lm_head.weight)

    # Per-layer tensors
    for bid, block in enumerate(model.core):
        prefix = f"blk.{bid}"
        _add(f"{prefix}.attn_norm.weight", block.attn_norm.weight, force_f32=True)
        _add(f"{prefix}.ffn_norm.weight", block.ffn_norm.weight, force_f32=True)

        if is_mla_moe:
            attn = block.attn
            perm = _neox_to_interleaved_perm(attn.rope_head_dim)

            # Permute decoupled RoPE rows of Q projection to match llama.cpp interleaved RoPE
            q_w = attn.q_proj.weight.detach().clone().view(attn.n_heads, attn.qk_head_dim, cfg.d_model)
            q_w[:, attn.nope_head_dim :, :] = q_w[:, attn.nope_head_dim :, :][:, perm, :]
            _add(f"{prefix}.attn_q.weight", q_w.reshape(-1, cfg.d_model))

            # Permute decoupled RoPE rows of kv_down_with_rope
            kv_a = attn.kv_down_with_rope.weight.detach().clone()
            kv_a[attn.kv_lora_rank :, :] = kv_a[attn.kv_lora_rank :, :][perm, :]
            _add(f"{prefix}.attn_kv_a_mqa.weight", kv_a)
            _add(f"{prefix}.attn_kv_a_norm.weight", attn.kv_norm.weight, force_f32=True)

            # Split kv_up into attn_k_b [n_heads, kv_lora_rank, nope] & attn_v_b [n_heads, v_dim, kv_lora_rank]
            kv_b = attn.kv_up.weight.detach().view(
                attn.n_heads, attn.nope_head_dim + attn.v_head_dim, attn.kv_lora_rank
            )
            k_b = kv_b[:, : attn.nope_head_dim, :].transpose(1, 2).contiguous()  # [H, r, nope]
            v_b = kv_b[:, attn.nope_head_dim :, :].contiguous()  # [H, v, r]
            _add(f"{prefix}.attn_k_b.weight", k_b)
            _add(f"{prefix}.attn_v_b.weight", v_b)
            _add(f"{prefix}.attn_output.weight", attn.o_proj.weight)

            if block.is_moe:
                # Fine-Grained MoE: router + aux-free bias + shared expert + stacked routed experts
                moe = block.ffn
                _add(f"{prefix}.ffn_gate_inp.weight", moe.router.weight, force_f32=True)
                _add(f"{prefix}.exp_probs_b.bias", moe.expert_bias, force_f32=True)

                if moe.shared_expert is not None:
                    s_gate, s_up = moe.shared_expert.w_gate_up.weight.chunk(2, dim=0)
                    _add(f"{prefix}.ffn_gate_shexp.weight", s_gate)
                    _add(f"{prefix}.ffn_up_shexp.weight", s_up)
                    _add(f"{prefix}.ffn_down_shexp.weight", moe.shared_expert.w_down.weight)

                # Batched 3D routed expert weights: w_gate_up [E, D, 2H] -> gate/up [E, H, D]; w_down [E, H, D] -> [E, D, H]
                g_all, u_all = moe.w_gate_up.detach().chunk(2, dim=-1)
                _add(f"{prefix}.ffn_gate_exps.weight", g_all.transpose(1, 2).contiguous())
                _add(f"{prefix}.ffn_up_exps.weight", u_all.transpose(1, 2).contiguous())
                _add(f"{prefix}.ffn_down_exps.weight", moe.w_down.detach().transpose(1, 2).contiguous())
            else:
                # Leading dense SwiGLU block (matches llama.cpp deepseek2 leading_dense_block_count)
                d_gate, d_up = block.ffn.w_gate_up.weight.chunk(2, dim=0)
                _add(f"{prefix}.ffn_gate.weight", d_gate)
                _add(f"{prefix}.ffn_up.weight", d_up)
                _add(f"{prefix}.ffn_down.weight", block.ffn.w_down.weight)
        else:
            # Standard Dense Llama GGUF
            attn = block.attn
            _add(f"{prefix}.attn_q.weight", attn.q_proj.weight)
            _add(f"{prefix}.attn_k.weight", attn.k_proj.weight)
            _add(f"{prefix}.attn_v.weight", attn.v_proj.weight)
            _add(f"{prefix}.attn_output.weight", attn.o_proj.weight)
            if hasattr(attn.q_norm, "weight"):
                _add(f"{prefix}.attn_q_norm.weight", attn.q_norm.weight, force_f32=True)
            if hasattr(attn.k_norm, "weight"):
                _add(f"{prefix}.attn_k_norm.weight", attn.k_norm.weight, force_f32=True)
            g_w, u_w = block.ffn.w_gate_up.weight.chunk(2, dim=0)
            _add(f"{prefix}.ffn_gate.weight", g_w)
            _add(f"{prefix}.ffn_up.weight", u_w)
            _add(f"{prefix}.ffn_down.weight", block.ffn.w_down.weight)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[GGUF Export] Wrote {out_path} ({arch_str}, {out_type}, {size_mb:.1f} MB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DeepKedi checkpoint to GGUF (LM Studio / llama.cpp).")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--tokenizer-dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True, help="Output .gguf file path.")
    parser.add_argument(
        "--out-type",
        type=str,
        default="q8_0",
        choices=["f16", "bf16", "q8_0", "q5_0", "q4_0", "q4_1", "f32"],
    )
    parser.add_argument("--name", type=str, default=None, help="Optional general.name override in GGUF metadata.")
    args = parser.parse_args()

    export_to_gguf(args.checkpoint_dir, args.tokenizer_dir, args.output, out_type=args.out_type, model_name=args.name)


if __name__ == "__main__":
    main()
