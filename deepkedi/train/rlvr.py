"""High-throughput Cloud RLVR (Dr. GRPO + DAPO + Replay NLL Anchor + Online RFT) Trainer.

Key features engineered for 100K-400K+ verified rollouts on consumer/cloud GPUs:
  1. Left-padded multi-prompt batched KV-cache decoding (P prompts x G rollouts in parallel).
  2. Parallel CPU verification via reusable ``ProcessPoolExecutor``.
  3. Dr. GRPO centered advantages (no std explosion, fixed-constant length normalization).
  4. DAPO Clip-Higher (``clip_low=0.20, clip_high=0.28``) + dynamic zero-variance group filtering.
  5. Multi-epoch inner clipped policy updates (``ppo_epochs=2``) per rollout batch.
  6. Pretraining / SFT Replay NLL Anchor (``replay_nll_weight=0.05`` every N steps) +
     Schulman unbiased k3 KL penalty to lock raw base benchmark calibration.
  7. Automatic zero-cost harvesting of high-reward verified traces for Online RFT refresh.
  8. Mid-run held-out eval, wall-clock budget guard, and optional HF Hub checkpoint sync.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from deepkedi.data.rlvr_tasks import score_rollouts_batch
from deepkedi.models import DeepKediForCausalLM
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.rocm_utils import (
    get_autocast_ctx,
    get_device,
    peak_vram_mb,
    save_checkpoint,
    seed_everything,
)


@dataclass
class RLVRConfig:
    steps: int = 1000
    prompts_per_step: int = 12
    group_size: int = 8
    max_new_tokens: int = 256
    temperature: float = 0.85
    top_p: float = 0.95
    lr: float = 6e-6
    warmup_steps: int = 15
    min_lr_ratio: float = 0.15
    kl_coef: float = 0.05
    clip_low: float = 0.20
    clip_high: float = 0.28
    ppo_epochs: int = 2
    grad_clip: float = 1.0
    logprob_micro_batch: int = 16
    dynamic_filter_min_spread: float = 0.05
    max_resample_rounds: int = 2
    use_dr_grpo: bool = True
    replay_nll_weight: float = 0.05
    replay_every: int = 4
    replay_seq_len: int = 1024
    replay_batch_size: int = 2
    verify_workers: int = 8
    code_timeout_s: float = 1.5
    harvest_min_reward: float = 0.90
    eval_every: int = 200
    save_every: int = 150
    max_wall_minutes: float | None = None
    grad_checkpointing: bool = False
    dtype: str = "bf16"
    seed: int = 42


def _build_left_padded_batch(
    prompt_id_lists: list[list[int]],
    group_size: int,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Repeat each prompt ``group_size`` times and left-pad to ``max_prompt_len``."""
    expanded: list[list[int]] = []
    for p in prompt_id_lists:
        for _ in range(group_size):
            expanded.append(p)
    max_len = max(len(p) for p in expanded)
    bsz = len(expanded)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    for i, p in enumerate(expanded):
        lp = len(p)
        input_ids[i, max_len - lp :] = torch.tensor(p, dtype=torch.long, device=device)
        attn_mask[i, max_len - lp :] = True
    return input_ids, attn_mask, max_len


def _compute_completion_tensors(
    gen_ids: torch.Tensor,
    prompt_attn_mask: torch.Tensor,
    prompt_max_len: int,
    pad_id: int,
    stop_ids: set[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact full ``attn_mask``, ``pos_ids``, and ``comp_mask`` for generated sequences."""
    bsz, total_len = gen_ids.shape
    comp_len = total_len - prompt_max_len
    dev = gen_ids.device

    comp_ids = gen_ids[:, prompt_max_len:]  # [B, C]
    # A completion token is active up to AND INCLUDING the first stop token (eos/im_end)
    comp_mask = torch.zeros((bsz, comp_len), dtype=torch.float32, device=dev)
    comp_valid_bool = torch.zeros((bsz, comp_len), dtype=torch.bool, device=dev)
    for i in range(bsz):
        row = comp_ids[i].tolist()
        for t, tid in enumerate(row):
            if tid == pad_id:
                break
            comp_mask[i, t] = 1.0
            comp_valid_bool[i, t] = True
            if tid in stop_ids:
                break

    full_attn_mask = torch.cat([prompt_attn_mask, comp_valid_bool], dim=1)  # [B, T]
    full_pos_ids = (full_attn_mask.long().cumsum(dim=-1) - 1).clamp(min=0)  # [B, T]
    return full_attn_mask, full_pos_ids, comp_mask


def _batched_completion_logprobs(
    model: DeepKediForCausalLM,
    gen_ids: torch.Tensor,
    full_attn_mask: torch.Tensor,
    full_pos_ids: torch.Tensor,
    prompt_max_len: int,
    dtype_name: str,
    micro_batch: int,
    require_grad: bool = False,
) -> torch.Tensor:
    """Compute per-token log-probs over ``gen_ids[:, prompt_max_len:]`` in VRAM-safe micro-batches."""
    bsz = gen_ids.size(0)
    dev = gen_ids.device
    chunks: list[torch.Tensor] = []
    ctx = torch.enable_grad() if require_grad else torch.no_grad()
    with ctx:
        for start in range(0, bsz, micro_batch):
            end = min(start + micro_batch, bsz)
            inp = gen_ids[start:end, :-1]
            am = full_attn_mask[start:end, :-1]
            pos = full_pos_ids[start:end, :-1]
            targets = gen_ids[start:end, prompt_max_len:]
            with get_autocast_ctx(dtype_name, dev):
                out = model(inp, attention_mask=am, position_ids=pos)
            logits = out.logits[:, prompt_max_len - 1 :, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tok_lp = torch.gather(lp, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            chunks.append(tok_lp)
    return torch.cat(chunks, dim=0)


def build_replay_blocks(
    replay_texts: list[str],
    tokenizer: DeepKediTokenizer,
    seq_len: int = 1024,
) -> list[list[int]]:
    """Pack raw pretraining/SFT replay texts into dense fixed-length LM blocks."""
    buf: list[int] = []
    blocks: list[list[int]] = []
    eos = tokenizer.eos_id
    for txt in replay_texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= seq_len + 1:
            blocks.append(buf[: seq_len + 1])
            buf = buf[seq_len + 1 :]
    return blocks


@torch.no_grad()
def evaluate_rlvr_suite(
    model: DeepKediForCausalLM,
    tokenizer: DeepKediTokenizer,
    eval_prompts: list[dict[str, Any]],
    device: torch.device,
    dtype_name: str = "bf16",
    max_new_tokens: int = 256,
    batch_size: int = 20,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """Fast batched greedy evaluation across all 10 RLVR domains."""
    model.eval()
    stop_ids = {tokenizer.im_end_id, tokenizer.eos_id}
    all_rewards: list[dict[str, float]] = []
    per_domain: dict[str, list[float]] = {}
    samples: list[dict[str, Any]] = []

    for start in range(0, len(eval_prompts), batch_size):
        chunk = eval_prompts[start : start + batch_size]
        p_lists: list[list[int]] = []
        for item in chunk:
            p_str = tokenizer.render_chat(
                item["messages"],
                tools=item.get("tools"),
                add_generation_prompt=True,
                prefill_thinking=False,
                add_bos=True,
            )
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            max_p = max(128, model.cfg.max_seq_len - max_new_tokens - 16)
            if len(p_ids) > max_p:
                p_ids = p_ids[-max_p:]
            p_lists.append(p_ids)

        inp, am, p_max = _build_left_padded_batch(p_lists, 1, tokenizer.pad_id, device)
        with get_autocast_ctx(dtype_name, device):
            gen = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                stop_token_ids=stop_ids,
                attention_mask=am,
            )

        comps: list[str] = []
        for i in range(len(chunk)):
            c_ids = [t for t in gen[i, p_max:].tolist() if t != tokenizer.pad_id]
            comps.append(tokenizer.decode(c_ids, skip_special_tokens=False))

        r_dicts = score_rollouts_batch(comps, chunk, tokenizer, executor=executor)
        for item, comp, rd in zip(chunk, comps, r_dicts):
            all_rewards.append(rd)
            dom = item.get("domain", "unknown")
            per_domain.setdefault(dom, []).append(rd["total"])
            if len(samples) < 10 and sum(1 for s in samples if s["domain"] == dom) == 0:
                samples.append(
                    {
                        "domain": dom,
                        "user": item["messages"][-1].content[:220],
                        "completion": comp[:420],
                        "reward": rd,
                    }
                )

    n = max(len(all_rewards), 1)
    return {
        "n": len(all_rewards),
        "mean_reward": round(sum(r["total"] for r in all_rewards) / n, 4),
        "format_valid_rate": round(sum(1 for r in all_rewards if r["format"] > 0) / n, 4),
        "stopped_rate": round(sum(r.get("stopped", 0.0) for r in all_rewards) / n, 4),
        "task_score": round(sum(r["task"] for r in all_rewards) / (n * 0.80), 4),
        "per_domain_reward": {
            d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(per_domain.items())
        },
        "samples": samples,
    }


class RLVRTrainer:
    """High-throughput batched Dr. GRPO + DAPO + Replay NLL + Trace Harvester."""

    def __init__(
        self,
        model: DeepKediForCausalLM,
        tokenizer: DeepKediTokenizer,
        cfg: RLVRConfig,
        replay_blocks: list[list[int]] | None = None,
        on_checkpoint: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = get_device()
        self.model = model.to(self.device)
        self.model.grad_checkpointing = bool(cfg.grad_checkpointing)
        self.tokenizer = tokenizer
        self.replay_blocks = replay_blocks or []
        self.on_checkpoint = on_checkpoint

        # Exact dropless MoE dispatch + frozen expert_bias during RL for 0.001 step-1 KL!
        for mod in self.model.modules():
            if hasattr(mod, "exact_dispatch_in_train"):
                mod.exact_dispatch_in_train = True

        self.ref_model = copy.deepcopy(self.model).to(self.device)
        if cfg.dtype == "bf16" and self.device.type == "cuda":
            self.ref_model = self.ref_model.to(torch.bfloat16)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

    def _run_replay_nll_step(self, rng: random.Random) -> float:
        """One lightweight Pretraining/SFT replay NLL anchor step (accumulates grad before step)."""
        if not self.replay_blocks or self.cfg.replay_nll_weight <= 0.0:
            return 0.0
        bsz = min(self.cfg.replay_batch_size, len(self.replay_blocks))
        chosen = [self.replay_blocks[rng.randrange(len(self.replay_blocks))] for _ in range(bsz)]
        batch = torch.tensor(chosen, dtype=torch.long, device=self.device)
        x = batch[:, :-1]
        y = batch[:, 1:]
        self.model.train()
        with get_autocast_ctx(self.cfg.dtype, self.device):
            out = self.model(x)
            logits = out.logits.float()
        loss_ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        scaled = loss_ce * self.cfg.replay_nll_weight
        scaled.backward()
        return float(loss_ce.item())

    def train(
        self,
        prompts: list[dict[str, Any]],
        output_dir: str | Path,
        eval_prompts: list[dict[str, Any]] | None = None,
        harvest_path: str | Path | None = None,
        verbose: bool = True,
    ) -> dict[str, Any]:
        seed_everything(self.cfg.seed)
        rng = random.Random(self.cfg.seed)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stop_ids = {self.tokenizer.im_end_id, self.tokenizer.eos_id}

        harvest_file = Path(harvest_path) if harvest_path else (out_dir / "rft_verified_traces.jsonl")
        harvest_file.parent.mkdir(parents=True, exist_ok=True)
        seen_harvest: set[str] = set()
        if harvest_file.exists():
            for ln in harvest_file.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        rec = json.loads(ln)
                        seen_harvest.add(rec.get("key", ""))
                    except Exception:
                        pass

        history: list[dict[str, Any]] = []
        eval_log: list[dict[str, Any]] = []
        total_rollouts = 0
        total_harvested = 0
        prompt_cursor = 0
        t0 = time.perf_counter()

        def _next_prompts(k: int) -> list[dict[str, Any]]:
            nonlocal prompt_cursor
            batch_items = []
            for _ in range(k):
                batch_items.append(prompts[prompt_cursor % len(prompts)])
                prompt_cursor += 1
            return batch_items

        max_prompt_tok = max(128, self.model.cfg.max_seq_len - self.cfg.max_new_tokens - 16)
        workers = max(1, int(self.cfg.verify_workers))

        with ProcessPoolExecutor(max_workers=workers) as executor:
            # Optional pre-RL baseline eval
            if eval_prompts:
                pre_ev = evaluate_rlvr_suite(
                    self.model, self.tokenizer, eval_prompts, self.device,
                    dtype_name=self.cfg.dtype, max_new_tokens=self.cfg.max_new_tokens,
                    executor=executor,
                )
                eval_log.append({"step": 0, **pre_ev})
                if verbose:
                    print(
                        f"[RLVR Eval step=0] reward={pre_ev['mean_reward']:.3f} | "
                        f"task={pre_ev['task_score']:.1%} | fmt={pre_ev['format_valid_rate']:.1%} | "
                        f"stop={pre_ev['stopped_rate']:.1%} | {pre_ev['per_domain_reward']}",
                        flush=True,
                    )

            for step in range(1, self.cfg.steps + 1):
                if self.cfg.max_wall_minutes is not None:
                    elapsed_min = (time.perf_counter() - t0) / 60.0
                    if elapsed_min >= self.cfg.max_wall_minutes:
                        if verbose:
                            print(f"[RLVR] Reached max_wall_minutes={self.cfg.max_wall_minutes:.1f}m at step {step-1}; saving cleanly.", flush=True)
                        break

                # Clean linear warmup -> cosine LR schedule (prevents AdamW step-1 KL spike)
                wu = min(self.cfg.warmup_steps, max(1, self.cfg.steps // 4)) if self.cfg.warmup_steps > 0 else 0
                if wu > 0 and step <= wu:
                    cur_lr = self.cfg.lr * (step / float(wu))
                else:
                    prog = (step - wu) / max(self.cfg.steps - wu, 1)
                    min_r = self.cfg.min_lr_ratio
                    cur_lr = self.cfg.lr * (min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in self.optimizer.param_groups:
                    pg["lr"] = cur_lr

                t_step = time.perf_counter()

                # 1. Sample rollouts with DAPO Dynamic Group Filtering
                kept_groups: list[dict[str, Any]] = []
                all_step_rewards: list[float] = []
                all_step_fmt: list[float] = []
                all_step_stop: list[float] = []
                all_step_task: list[float] = []
                need = self.cfg.prompts_per_step

                for _round in range(1 + self.cfg.max_resample_rounds):
                    if len(kept_groups) >= need:
                        break
                    ask = need - len(kept_groups)
                    cand_items = _next_prompts(ask)
                    p_id_lists: list[list[int]] = []
                    for item in cand_items:
                        p_str = self.tokenizer.render_chat(
                            item["messages"],
                            tools=item.get("tools"),
                            add_generation_prompt=True,
                            prefill_thinking=False,
                            add_bos=True,
                        )
                        p_ids = self.tokenizer.encode(p_str, add_special_tokens=False)
                        if len(p_ids) > max_prompt_tok:
                            p_ids = p_ids[-max_prompt_tok:]
                        p_id_lists.append(p_ids)

                    batch_in, batch_am, p_max = _build_left_padded_batch(
                        p_id_lists, self.cfg.group_size, self.tokenizer.pad_id, self.device
                    )

                    self.model.eval()
                    with torch.no_grad(), get_autocast_ctx(self.cfg.dtype, self.device):
                        gen_ids = self.model.generate(
                            batch_in,
                            max_new_tokens=self.cfg.max_new_tokens,
                            temperature=self.cfg.temperature,
                            top_p=self.cfg.top_p,
                            stop_token_ids=stop_ids,
                            attention_mask=batch_am,
                        )
                    if gen_ids.size(1) <= p_max:
                        continue

                    full_am, full_pos, comp_mask = _compute_completion_tensors(
                        gen_ids, batch_am, p_max, self.tokenizer.pad_id, stop_ids
                    )

                    # Decode & score all ask * G completions in parallel!
                    G = self.cfg.group_size
                    flat_comps: list[str] = []
                    flat_items: list[dict[str, Any]] = []
                    for pi, item in enumerate(cand_items):
                        for gi in range(G):
                            row_i = pi * G + gi
                            c_toks = [t for t in gen_ids[row_i, p_max:].tolist() if t != self.tokenizer.pad_id]
                            flat_comps.append(self.tokenizer.decode(c_toks, skip_special_tokens=False))
                            flat_items.append(item)

                    r_dicts = score_rollouts_batch(
                        flat_comps,
                        flat_items,
                        self.tokenizer,
                        executor=executor,
                        code_timeout_s=self.cfg.code_timeout_s,
                    )
                    total_rollouts += len(r_dicts)

                    # Harvest high-reward verified traces for Online RFT at zero extra cost!
                    with harvest_file.open("a", encoding="utf-8") as hf:
                        for item, comp, rd in zip(flat_items, flat_comps, r_dicts):
                            if rd["total"] >= self.cfg.harvest_min_reward and rd.get("stopped", 0.0) > 0.5:
                                hkey = hashlib.md5((item["messages"][-1].content + "||" + comp).encode("utf-8")).hexdigest()
                                if hkey not in seen_harvest:
                                    seen_harvest.add(hkey)
                                    msgs_ser = [{"role": m.role, "content": m.content} for m in item["messages"]]
                                    clean_comp = comp.replace("<|im_end|>", "").replace("<|eos|>", "").strip()
                                    rec = {
                                        "key": hkey,
                                        "domain": item.get("domain", "unknown"),
                                        "reward": rd["total"],
                                        "messages": msgs_ser + [{"role": "assistant", "content": clean_comp}],
                                        "has_tools": item.get("tools") is not None,
                                    }
                                    hf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    total_harvested += 1

                    # Partition back into per-prompt groups & apply dynamic spread filtering
                    for pi in range(len(cand_items)):
                        sl = slice(pi * G, (pi + 1) * G)
                        g_rds = r_dicts[sl]
                        g_rews = [rd["total"] for rd in g_rds]
                        all_step_rewards.extend(g_rews)
                        all_step_fmt.extend([1.0 if rd["format"] > 0 else 0.0 for rd in g_rds])
                        all_step_stop.extend([rd.get("stopped", 0.0) for rd in g_rds])
                        all_step_task.extend([rd["task"] / 0.80 for rd in g_rds])

                        spread = max(g_rews) - min(g_rews)
                        g_cmask = comp_mask[sl]
                        if g_cmask.sum().item() < 1.0:
                            continue
                        if spread < self.cfg.dynamic_filter_min_spread and _round < self.cfg.max_resample_rounds:
                            continue
                        r_t = torch.tensor(g_rews, dtype=torch.float32, device=self.device)
                        if self.cfg.use_dr_grpo:
                            # Dr. GRPO: centered advantage (no std explosion!)
                            adv = r_t - r_t.mean()
                        else:
                            adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)
                        kept_groups.append(
                            {
                                "gen_ids": gen_ids[sl].detach(),
                                "full_am": full_am[sl].detach(),
                                "full_pos": full_pos[sl].detach(),
                                "comp_mask": g_cmask.detach(),
                                "prompt_max_len": p_max,
                                "adv": adv.detach(),
                            }
                        )

                if not kept_groups:
                    continue

                # 2. Precompute detached ref_lp & old_lp ONCE before inner PPO/GRPO epochs
                self.model.eval()
                for grp in kept_groups:
                    grp["ref_lp"] = _batched_completion_logprobs(
                        self.ref_model, grp["gen_ids"], grp["full_am"], grp["full_pos"],
                        grp["prompt_max_len"], self.cfg.dtype, self.cfg.logprob_micro_batch,
                        require_grad=False,
                    )
                    grp["old_lp"] = _batched_completion_logprobs(
                        self.model, grp["gen_ids"], grp["full_am"], grp["full_pos"],
                        grp["prompt_max_len"], self.cfg.dtype, self.cfg.logprob_micro_batch,
                        require_grad=False,
                    )

                # 3. Inner clipped DAPO / Dr. GRPO updates (mu = ppo_epochs)
                step_loss = 0.0
                step_kl = 0.0
                replay_loss_val = 0.0
                n_grp = len(kept_groups)
                fixed_denom = float(self.cfg.group_size * self.cfg.max_new_tokens)

                for ep in range(self.cfg.ppo_epochs):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.model.train()
                    ep_kl_vals: list[float] = []
                    ep_loss_val = 0.0

                    for grp in kept_groups:
                        cur_lp = _batched_completion_logprobs(
                            self.model, grp["gen_ids"], grp["full_am"], grp["full_pos"],
                            grp["prompt_max_len"], self.cfg.dtype, self.cfg.logprob_micro_batch,
                            require_grad=True,
                        )
                        ratio = torch.exp((cur_lp - grp["old_lp"]).clamp(-10.0, 10.0))
                        adv_exp = grp["adv"].unsqueeze(-1)
                        surr1 = ratio * adv_exp
                        surr2 = torch.clamp(
                            ratio, 1.0 - self.cfg.clip_low, 1.0 + self.cfg.clip_high
                        ) * adv_exp
                        pg_obj = torch.minimum(surr1, surr2)

                        log_ratio_ref = (grp["ref_lp"] - cur_lp).clamp(-10.0, 10.0)
                        kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
                        cmask = grp["comp_mask"]
                        tok_loss = -(pg_obj - self.cfg.kl_coef * kl) * cmask

                        if self.cfg.use_dr_grpo:
                            # Dr. GRPO fixed-constant denominator (zero length bias!)
                            loss = tok_loss.sum() / (fixed_denom * n_grp)
                        else:
                            loss = tok_loss.sum() / (cmask.sum().clamp(min=1.0) * n_grp)

                        loss.backward()
                        ep_loss_val += float(loss.item())
                        ep_kl_vals.append(float(((kl * cmask).sum() / cmask.sum().clamp(min=1.0)).item()))

                    # Pretraining/SFT Replay NLL Anchor on last inner epoch every replay_every steps
                    if ep == self.cfg.ppo_epochs - 1 and (step % max(self.cfg.replay_every, 1) == 0):
                        replay_loss_val = self._run_replay_nll_step(rng)

                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.optimizer.step()
                    step_loss = ep_loss_val
                    step_kl = sum(ep_kl_vals) / max(len(ep_kl_vals), 1)

                dt_step = time.perf_counter() - t_step
                mean_r = sum(all_step_rewards) / max(len(all_step_rewards), 1)
                fmt_r = sum(all_step_fmt) / max(len(all_step_fmt), 1)
                stop_r = sum(all_step_stop) / max(len(all_step_stop), 1)
                task_r = sum(all_step_task) / max(len(all_step_task), 1)

                rec = {
                    "step": step,
                    "rollouts": total_rollouts,
                    "harvested": total_harvested,
                    "kept_groups": n_grp,
                    "mean_reward": round(mean_r, 4),
                    "task_score": round(task_r, 4),
                    "format_rate": round(fmt_r, 4),
                    "stopped_rate": round(stop_r, 4),
                    "mean_kl": round(step_kl, 5),
                    "loss": round(step_loss, 5),
                    "replay_ce": round(replay_loss_val, 4),
                    "lr": round(cur_lr, 8),
                    "step_s": round(dt_step, 2),
                }
                history.append(rec)

                if verbose and (step == 1 or step % 10 == 0 or step == self.cfg.steps):
                    el_m = (time.perf_counter() - t0) / 60.0
                    print(
                        f"  [RLVR {step:4d}/{self.cfg.steps}] roll={total_rollouts:6d} | "
                        f"rew={mean_r:.3f} | task={task_r:5.1%} | fmt={fmt_r:5.1%} | stop={stop_r:5.1%} | "
                        f"kl={step_kl:.4f} | rep_ce={replay_loss_val:.2f} | harv={total_harvested:5d} | "
                        f"{dt_step:.1f}s/st ({el_m:.1f}m)",
                        flush=True,
                    )

                if eval_prompts and self.cfg.eval_every > 0 and (step % self.cfg.eval_every == 0):
                    ev = evaluate_rlvr_suite(
                        self.model, self.tokenizer, eval_prompts, self.device,
                        dtype_name=self.cfg.dtype, max_new_tokens=self.cfg.max_new_tokens,
                        executor=executor,
                    )
                    eval_log.append({"step": step, **ev})
                    if verbose:
                        print(
                            f"[RLVR Eval step={step}] reward={ev['mean_reward']:.3f} | "
                            f"task={ev['task_score']:.1%} | fmt={ev['format_valid_rate']:.1%} | "
                            f"stop={ev['stopped_rate']:.1%} | {ev['per_domain_reward']}",
                            flush=True,
                        )

                if self.cfg.save_every > 0 and (step % self.cfg.save_every == 0) and step < self.cfg.steps:
                    ckpt_dir = out_dir / "checkpoint_rlvr_latest"
                    save_checkpoint(self.model, ckpt_dir, extra_meta={"step": step, "rollouts": total_rollouts})
                    (out_dir / "rlvr_history.json").write_text(
                        json.dumps({"config": asdict(self.cfg), "history": history, "evals": eval_log}, indent=2),
                        encoding="utf-8",
                    )
                    if self.on_checkpoint is not None:
                        self.on_checkpoint(ckpt_dir, step, total_rollouts)

            # Final eval
            if eval_prompts:
                post_ev = evaluate_rlvr_suite(
                    self.model, self.tokenizer, eval_prompts, self.device,
                    dtype_name=self.cfg.dtype, max_new_tokens=self.cfg.max_new_tokens,
                    executor=executor,
                )
                eval_log.append({"step": len(history), "final": True, **post_ev})
                if verbose:
                    print(
                        f"[RLVR Eval FINAL] reward={post_ev['mean_reward']:.3f} | "
                        f"task={post_ev['task_score']:.1%} | fmt={post_ev['format_valid_rate']:.1%} | "
                        f"stop={post_ev['stopped_rate']:.1%} | {post_ev['per_domain_reward']}",
                        flush=True,
                    )

        ckpt_final = out_dir / "checkpoint_rlvr_final"
        save_checkpoint(
            self.model,
            ckpt_final,
            extra_meta={"steps": len(history), "rollouts": total_rollouts, "harvested": total_harvested},
        )
        summary = {
            "config": asdict(self.cfg),
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "peak_vram_mb": round(peak_vram_mb(), 1),
            "total_rollouts": total_rollouts,
            "total_harvested": total_harvested,
            "harvest_file": str(harvest_file),
            "checkpoint_dir": str(ckpt_final),
            "history": history,
            "evals": eval_log,
        }
        (out_dir / "rlvr_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if self.on_checkpoint is not None:
            self.on_checkpoint(ckpt_final, len(history), total_rollouts)
        return summary
