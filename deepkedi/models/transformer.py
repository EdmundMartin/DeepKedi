"""Unified DeepKedi Causal Language Model supporting Looped & Non-Looped architectures.

A single clean model class powers the entire DeepKedi Architecture Zoo:
  - Non-Looped: Dense (GQA), MoE, MLA, Hybrid GLA+GQA, mHC-Dense
  - Looped: Looped Dense, Looped MoE, Looped MLA, Looped Hybrid
    (Prelude -> Recurrent Core x K -> Coda, with input injection, AdaRMSNorm step
     conditioning, optional deep supervision, truncated BPTT, and dynamic test-time
     loop scaling ``num_loops``!)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from deepkedi.config import ModelConfig
from deepkedi.models.attention import GatedLinearAttention, GQAAttention, MLAAttention
from deepkedi.models.blocks import MHCTransformerBlock, TransformerBlock
from deepkedi.models.layers import RMSNorm
from deepkedi.models.moe import DeepSeekMoE


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    lm_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    past_key_values: list[Any] | None = None
    num_loops_used: int = 1


class DeepKediForCausalLM(nn.Module):
    """Composable DeepKedi Language Model (Looped & Non-Looped)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_mhc = cfg.residual_type == "mhc"
        self.is_looped = cfg.loop.enabled
        self.grad_checkpointing = False

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

        block_cls = MHCTransformerBlock if self.use_mhc else TransformerBlock

        if not self.is_looped:
            self.prelude = nn.ModuleList()
            self.core = nn.ModuleList(
                [block_cls(cfg, layer_idx=i, use_step_cond=False) for i in range(cfg.n_layers)]
            )
            self.coda = nn.ModuleList()
            self.step_embed = None
            self.input_inject_gate = None
            self.input_inject_proj = None
            self.input_inject_norm = None
        else:
            lp = cfg.loop
            use_ada = lp.step_conditioning == "ada_norm"
            cond_dim = cfg.d_model if lp.step_conditioning in {"ada_norm", "embed"} else None

            self.prelude = nn.ModuleList(
                [block_cls(cfg, layer_idx=i, use_step_cond=False) for i in range(lp.prelude_layers)]
            )
            self.core = nn.ModuleList(
                [
                    block_cls(
                        cfg,
                        layer_idx=lp.prelude_layers + i,
                        use_step_cond=use_ada,
                        cond_dim=cond_dim,
                    )
                    for i in range(lp.core_layers)
                ]
            )
            self.coda = nn.ModuleList(
                [
                    block_cls(cfg, layer_idx=lp.prelude_layers + lp.core_layers + i, use_step_cond=False)
                    for i in range(lp.coda_layers)
                ]
            )

            # Learned step embeddings (indexed by loop iteration k, supporting extrapolation)
            if lp.step_conditioning in {"ada_norm", "embed"}:
                self.step_embed = nn.Embedding(lp.max_step_embeddings, cfg.d_model)
                nn.init.normal_(self.step_embed.weight, mean=0.0, std=0.02)
            else:
                self.step_embed = None

            # Input residual injection into recurrent core
            self.input_inject_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
            if lp.input_injection == "gate":
                # Gated blend: h = h + sigmoid(W([h, x0])) * x0 (initialized small)
                self.input_inject_gate = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=True)
                nn.init.zeros_(self.input_inject_gate.weight)
                nn.init.constant_(self.input_inject_gate.bias, -2.0)
                self.input_inject_proj = None
            elif lp.input_injection == "concat_proj":
                self.input_inject_proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
                self.input_inject_gate = None
            elif lp.input_injection == "add":
                self.input_inject_gate = None
                self.input_inject_proj = None
                self.input_inject_alpha = nn.Parameter(torch.tensor(0.25))
            else:
                self.input_inject_gate = None
                self.input_inject_proj = None

        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        eff_depth = max(self.cfg.effective_depth, 1)
        res_std = std / math.sqrt(2.0 * eff_depth)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                # Do not overwrite zero-initialized AdaRMSNorm projections or input inject gates
                if "proj" in name and isinstance(getattr(module, "_is_ada", None), bool):
                    continue
                if name.endswith(("o_proj", "w_down")):
                    nn.init.normal_(module.weight, mean=0.0, std=res_std)
                elif name.endswith("input_inject_gate"):
                    nn.init.zeros_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, -2.0)
                elif "attn_norm.proj" in name or "ffn_norm.proj" in name:
                    nn.init.zeros_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                    if module.bias is not None and "decay_proj" not in name:
                        nn.init.zeros_(module.bias)
            elif isinstance(module, DeepSeekMoE):
                nn.init.normal_(module.w_gate_up, mean=0.0, std=std)
                nn.init.normal_(module.w_down, mean=0.0, std=res_std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def resize_token_embeddings(self, new_vocab_size: int) -> None:
        """Safely resize token embeddings & LM head (e.g. after adding special tokens)."""
        old_vocab = self.embed_tokens.num_embeddings
        if new_vocab_size == old_vocab:
            return
        d_model = self.cfg.d_model
        device = self.embed_tokens.weight.device
        dtype = self.embed_tokens.weight.dtype

        new_emb = nn.Embedding(new_vocab_size, d_model, device=device, dtype=dtype)
        with torch.no_grad():
            n_copy = min(old_vocab, new_vocab_size)
            new_emb.weight[:n_copy].copy_(self.embed_tokens.weight[:n_copy])
            if new_vocab_size > old_vocab:
                mean_vec = self.embed_tokens.weight.mean(dim=0, keepdim=True)
                noise = torch.randn(new_vocab_size - old_vocab, d_model, device=device, dtype=dtype) * 0.01
                new_emb.weight[old_vocab:].copy_(mean_vec + noise)
        self.embed_tokens = new_emb

        new_head = nn.Linear(d_model, new_vocab_size, bias=False, device=device, dtype=dtype)
        if self.cfg.tie_word_embeddings:
            new_head.weight = self.embed_tokens.weight
        else:
            with torch.no_grad():
                n_copy = min(old_vocab, new_vocab_size)
                new_head.weight[:n_copy].copy_(self.lm_head.weight[:n_copy])
                if new_vocab_size > old_vocab:
                    mean_vec = self.lm_head.weight.mean(dim=0, keepdim=True)
                    new_head.weight[old_vocab:].copy_(mean_vec)
        self.lm_head = new_head
        self.cfg.vocab_size = new_vocab_size

    def configure_rope_scaling(
        self,
        max_seq_len: int,
        scaling_type: str = "yarn",
        scaling_factor: float | None = None,
        original_max_seq_len: int | None = None,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        mscale: float = 1.0,
        mscale_all_dim: float = 1.0,
    ) -> None:
        """Enable or update RoPE context scaling (YaRN / Linear / NTK) in-place without touching weights."""
        orig_len = int(
            original_max_seq_len
            or self.cfg.attention.rope_original_max_seq_len
            or self.cfg.max_seq_len
        )
        factor = float(scaling_factor) if scaling_factor is not None else max(1.0, max_seq_len / orig_len)
        self.cfg.max_seq_len = int(max_seq_len)
        self.cfg.attention.rope_scaling_type = scaling_type  # type: ignore[assignment]
        self.cfg.attention.rope_scaling_factor = factor
        self.cfg.attention.rope_original_max_seq_len = orig_len
        self.cfg.attention.yarn_beta_fast = float(beta_fast)
        self.cfg.attention.yarn_beta_slow = float(beta_slow)
        self.cfg.attention.yarn_mscale = float(mscale)
        self.cfg.attention.yarn_mscale_all_dim = float(mscale_all_dim)

        for mod in self.modules():
            if isinstance(mod, (GQAAttention, MLAAttention)):
                mod.configure_rope(self.cfg.attention, max_seq_len=self.cfg.max_seq_len)

    def enable_yarn(
        self,
        max_seq_len: int,
        factor: float | None = None,
        original_max_seq_len: int | None = None,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        mscale: float = 1.0,
        mscale_all_dim: float = 1.0,
    ) -> None:
        """Convenience wrapper to extend context length with DeepSeek-V3 YaRN in-place."""
        self.configure_rope_scaling(
            max_seq_len=max_seq_len,
            scaling_type="yarn",
            scaling_factor=factor,
            original_max_seq_len=original_max_seq_len,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            mscale=mscale,
            mscale_all_dim=mscale_all_dim,
        )

    def _run_block(
        self,
        block: nn.Module,
        h: torch.Tensor,
        past_kv: Any,
        use_cache: bool,
        step_cond: torch.Tensor | None,
        loop_step: int | None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any, torch.Tensor]:
        if self.grad_checkpointing and self.training and not use_cache:
            def _fn(x_in: torch.Tensor, sc: torch.Tensor | None):
                out, _, aux = block(
                    x_in,
                    past_kv=None,
                    use_cache=False,
                    step_cond=sc,
                    loop_step=loop_step,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                return out, aux

            out, aux = grad_ckpt(_fn, h, step_cond, use_reentrant=False)
            return out, None, aux
        return block(
            h,
            past_kv=past_kv,
            use_cache=use_cache,
            step_cond=step_cond,
            loop_step=loop_step,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )

    def _inject_input(self, h: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        mode = self.cfg.loop.input_injection
        if mode == "none":
            return h
        x0_norm = self.input_inject_norm(x0)
        if mode == "gate" and self.input_inject_gate is not None:
            gate = torch.sigmoid(self.input_inject_gate(torch.cat([h, x0_norm], dim=-1)))
            return h + gate * x0_norm
        if mode == "concat_proj" and self.input_inject_proj is not None:
            return self.input_inject_proj(torch.cat([h, x0_norm], dim=-1))
        if mode == "add":
            return h + self.input_inject_alpha * x0_norm
        return h

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.use_mhc:
            # Average multi-stream residual back to [B, T, D]
            h = h.mean(dim=-2)
        logits = self.lm_head(self.final_norm(h))
        if self.cfg.logit_softcap > 0.0:
            cap = self.cfg.logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits

    def _compute_ce_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        past_key_values: list[Any] | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> CausalLMOutput:
        h = self.embed_drop(self.embed_tokens(input_ids))  # [B, T, D]
        if self.use_mhc:
            h = h.unsqueeze(-2).expand(-1, -1, self.cfg.mhc_streams, -1).contiguous()

        total_aux = h.new_zeros((), dtype=torch.float32)
        present_kvs: list[Any] | None = [] if use_cache else None
        kv_cursor = 0

        def _next_past():
            nonlocal kv_cursor
            pkv = past_key_values[kv_cursor] if past_key_values is not None else None
            kv_cursor += 1
            return pkv

        if not self.is_looped:
            for block in self.core:
                h, pkv, aux = self._run_block(
                    block,
                    h,
                    _next_past(),
                    use_cache,
                    None,
                    None,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                total_aux = total_aux + aux
                if use_cache and present_kvs is not None:
                    present_kvs.append(pkv)
            logits = self._project_logits(h)
            lm_loss = self._compute_ce_loss(logits, labels) if labels is not None else None
            total_loss = (lm_loss + total_aux) if lm_loss is not None else None
            return CausalLMOutput(
                logits=logits,
                loss=total_loss,
                lm_loss=lm_loss,
                aux_loss=total_aux,
                past_key_values=present_kvs,
                num_loops_used=1,
            )

        # ---- Looped Transformer Execution: Prelude -> Core x K -> Coda ----
        lp = self.cfg.loop
        if num_loops is not None:
            k_loops = int(num_loops)
        elif self.training and lp.train_loop_min is not None and lp.train_loop_max is not None:
            k_loops = random.randint(lp.train_loop_min, lp.train_loop_max)
        else:
            k_loops = lp.num_loops

        # 1. Prelude
        for block in self.prelude:
            h, pkv, aux = self._run_block(block, h, _next_past(), use_cache, None, None)
            total_aux = total_aux + aux
            if use_cache and present_kvs is not None:
                present_kvs.append(pkv)

        x0 = h  # Anchor input representation for injection into every loop step

        # 2. Recurrent Core x K
        deep_sup_losses: list[torch.Tensor] = []
        bptt_cutoff = (k_loops - lp.bptt_steps) if (self.training and lp.bptt_steps is not None) else 0

        for step_idx in range(k_loops):
            if step_idx > 0 and step_idx == bptt_cutoff:
                h = h.detach()

            # Inject prelude anchor on step > 0 (on step 0, h IS x0)
            if step_idx > 0:
                h = self._inject_input(h, x0)

            step_cond: torch.Tensor | None = None
            if self.step_embed is not None:
                clamped_idx = min(step_idx, lp.max_step_embeddings - 1)
                emb = self.step_embed(torch.tensor(clamped_idx, device=h.device))
                if lp.step_conditioning == "ada_norm":
                    step_cond = emb
                elif lp.step_conditioning == "embed":
                    h = h + emb

            for block in self.core:
                h, pkv, aux = self._run_block(
                    block, h, _next_past(), use_cache, step_cond, step_idx
                )
                total_aux = total_aux + aux
                if use_cache and present_kvs is not None:
                    present_kvs.append(pkv)

            # Optional deep supervision on intermediate loop exits (excluding final step)
            if (
                self.training
                and labels is not None
                and lp.deep_supervision_weight > 0.0
                and step_idx < k_loops - 1
            ):
                # Quick projection via final_norm + lm_head (no extra coda compute overhead)
                inter_logits = self._project_logits(h)
                deep_sup_losses.append(self._compute_ce_loss(inter_logits, labels))

        # 3. Coda
        for block in self.coda:
            h, pkv, aux = self._run_block(block, h, _next_past(), use_cache, None, None)
            total_aux = total_aux + aux
            if use_cache and present_kvs is not None:
                present_kvs.append(pkv)

        logits = self._project_logits(h)
        lm_loss = self._compute_ce_loss(logits, labels) if labels is not None else None
        total_loss: torch.Tensor | None = None
        if lm_loss is not None:
            total_loss = lm_loss + total_aux
            if deep_sup_losses:
                ds_mean = torch.stack(deep_sup_losses).mean()
                total_loss = total_loss + lp.deep_supervision_weight * ds_mean

        return CausalLMOutput(
            logits=logits,
            loss=total_loss,
            lm_loss=lm_loss,
            aux_loss=total_aux,
            past_key_values=present_kvs,
            num_loops_used=k_loops,
        )

    # ------------------------------------------------------------------
    # Exact Accounting: Parameters, Active Parameters, FLOPs, KV-Cache
    # ------------------------------------------------------------------

    def _block_param_counts(self, block: nn.Module) -> tuple[int, int]:
        """Return ``(total_params, active_params_per_token)`` for a single block."""
        total = sum(p.numel() for p in block.parameters())
        inner = block.inner if isinstance(block, MHCTransformerBlock) else block
        if isinstance(inner.ffn, DeepSeekMoE):
            moe = inner.ffn
            all_routed = moe.w_gate_up.numel() + moe.w_down.numel()
            active_routed = int(all_routed * (moe.top_k / max(moe.num_routed_experts, 1)))
            active = total - all_routed + active_routed
        else:
            active = total
        return total, active

    def count_parameters(self, num_loops: int | None = None) -> dict[str, int]:
        """Return exact total, non-embedding, active-per-token, and effective params."""
        # Deduplicate tied weights using data_ptr
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()

        emb_params = self.embed_tokens.weight.numel()
        if not self.cfg.tie_word_embeddings:
            emb_params += self.lm_head.weight.numel()
        non_emb = total - emb_params

        # Active parameters executed per token (accounting for MoE sparsity AND loop repeats)
        k = num_loops if num_loops is not None else (self.cfg.loop.num_loops if self.is_looped else 1)
        active_per_pass = emb_params if not self.cfg.tie_word_embeddings else self.embed_tokens.weight.numel()
        effective_non_emb = 0
        for b in self.prelude:
            _, act = self._block_param_counts(b)
            effective_non_emb += act
        for b in self.core:
            _, act = self._block_param_counts(b)
            effective_non_emb += act * k
        for b in self.coda:
            _, act = self._block_param_counts(b)
            effective_non_emb += act

        return {
            "total": total,
            "non_embedding": non_emb,
            "active_non_embedding_per_token": effective_non_emb,
            "active_total_per_token": effective_non_emb + active_per_pass,
            "effective_depth": (
                len(self.prelude) + len(self.core) * k + len(self.coda)
                if self.is_looped
                else len(self.core)
            ),
        }

    def estimate_flops_per_token(self, seq_len: int, num_loops: int | None = None) -> float:
        """Estimate forward+backward training FLOPs per token (6 * N_active + attention FLOPs).

        Crucial for fair iso-FLOP scaling laws comparing Dense, MoE, Looped, MLA, and GLA!
        """
        counts = self.count_parameters(num_loops=num_loops)
        # Matmul FLOPs: 6 * N_active_non_emb + 6 * vocab_head (lm_head matmul)
        lm_head_params = self.cfg.d_model * self.cfg.vocab_size
        matmul_flops = 6.0 * (counts["active_non_embedding_per_token"] + lm_head_params)

        # Attention sequence-length FLOPs (quadratic for GQA/MLA, linear-chunked for GLA)
        k = num_loops if num_loops is not None else (self.cfg.loop.num_loops if self.is_looped else 1)

        def _attn_flops(block: nn.Module) -> float:
            inner = block.inner if isinstance(block, MHCTransformerBlock) else block
            attn = inner.attn
            if isinstance(attn, GQAAttention):
                # 12 * H * D_h * T (fwd+bwd for QK^T and AV)
                return 12.0 * attn.n_heads * attn.head_dim * seq_len
            if isinstance(attn, MLAAttention):
                return 6.0 * attn.n_heads * (attn.qk_head_dim + attn.v_head_dim) * seq_len
            if isinstance(attn, GatedLinearAttention):
                # Chunked intra + inter state update: linear in T, depends on chunk_size + key_dim
                return 12.0 * attn.n_heads * (attn.chunk_size * attn.key_dim + attn.key_dim * attn.val_dim)
            return 0.0

        attn_total = 0.0
        for b in self.prelude:
            attn_total += _attn_flops(b)
        for b in self.core:
            attn_total += _attn_flops(b) * k
        for b in self.coda:
            attn_total += _attn_flops(b)

        return matmul_flops + attn_total

    def kv_cache_bytes_per_token(self, bytes_per_elem: int = 2, num_loops: int | None = None) -> int:
        """Exact KV-cache memory in bytes per generated token (highlights MLA & GLA savings!)."""
        k = num_loops if num_loops is not None else (self.cfg.loop.num_loops if self.is_looped else 1)

        def _layer_kv_elems(block: nn.Module) -> int:
            inner = block.inner if isinstance(block, MHCTransformerBlock) else block
            attn = inner.attn
            if isinstance(attn, GQAAttention):
                return 2 * attn.n_kv_heads * attn.head_dim
            if isinstance(attn, MLAAttention):
                return attn.kv_lora_rank + attn.rope_head_dim
            if isinstance(attn, GatedLinearAttention):
                # Constant recurrent state (0 per additional token!)
                return 0
            return 0

        elems = 0
        for b in self.prelude:
            elems += _layer_kv_elems(b)
        for b in self.core:
            elems += _layer_kv_elems(b) * k
        for b in self.coda:
            elems += _layer_kv_elems(b)
        return elems * bytes_per_elem

    # ------------------------------------------------------------------
    # Generation (supports KV cache, sampling, stop tokens, & num_loops)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        stop_token_ids: set[int] | None = None,
        num_loops: int | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Autoregressive generation with exact KV caching (supports left-padded multi-prompt batches)."""
        was_training = self.training
        self.eval()

        stop_ids = stop_token_ids or {self.cfg.eos_token_id}
        generated = input_ids
        bsz = input_ids.size(0)
        dev = input_ids.device
        past_kv = None
        finished = torch.zeros(bsz, dtype=torch.bool, device=dev)

        cur_attn_mask: torch.Tensor | None = None
        next_pos: torch.Tensor | None = None
        if attention_mask is not None:
            cur_attn_mask = attention_mask.to(device=dev, dtype=torch.bool)
            prefill_pos = (cur_attn_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            next_pos = prefill_pos[:, -1:].clone()
        else:
            prefill_pos = None

        for step in range(max_new_tokens):
            cur_in = generated if step == 0 else generated[:, -1:]
            if generated.size(1) >= self.cfg.max_seq_len:
                break
            if cur_attn_mask is not None:
                cur_pos = prefill_pos if step == 0 else next_pos
                out = self(
                    cur_in,
                    past_key_values=past_kv,
                    use_cache=True,
                    num_loops=num_loops,
                    attention_mask=cur_attn_mask,
                    position_ids=cur_pos,
                )
            else:
                out = self(cur_in, past_key_values=past_kv, use_cache=True, num_loops=num_loops)
            past_kv = out.past_key_values
            next_logits = out.logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                for b_idx in range(bsz):
                    prev_ids = generated[b_idx].unique()
                    scores = next_logits[b_idx, prev_ids]
                    next_logits[b_idx, prev_ids] = torch.where(
                        scores > 0, scores / repetition_penalty, scores * repetition_penalty
                    )

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    k_val = min(top_k, next_logits.size(-1))
                    thresh = torch.topk(next_logits, k_val, dim=-1).values[:, -1:]
                    next_logits = next_logits.masked_fill(next_logits < thresh, float("-inf"))
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs, dim=-1)
                    remove = cum_probs > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    next_logits = torch.full_like(next_logits, float("-inf")).scatter(
                        -1, sorted_idx, sorted_logits
                    )
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            # Pad already-finished sequences
            next_token = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(next_token, self.cfg.pad_token_id),
                next_token,
            )
            generated = torch.cat([generated, next_token], dim=1)

            if cur_attn_mask is not None and next_pos is not None:
                # Active tokens get mask=True; finished trailing pads get mask=False
                cur_attn_mask = torch.cat([cur_attn_mask, (~finished).unsqueeze(-1)], dim=1)
                next_pos = next_pos + (~finished).long().unsqueeze(-1)

            for sid in stop_ids:
                finished = finished | (next_token.squeeze(-1) == sid)
            if finished.all():
                break

        if was_training:
            self.train()
        return generated
