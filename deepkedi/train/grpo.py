"""GRPO (Group Relative Policy Optimization) RL trainer for thinking & tool calling.

Implements DeepSeek-R1 style critic-free RL directly on local AMD ROCm GPUs:
  1. For each prompt, samples ``group_size`` completions from the current policy
     (supporting both Non-Looped and Looped models!).
  2. Parses each completion via ``DeepKediTokenizer.parse_output`` and scores it with
     verifiable rewards (format compliance, thinking tags, live tool execution accuracy,
     and final answer correctness).
  3. Computes group-normalized advantages: ``A_i = (r_i - mean(r)) / (std(r) + 1e-6)``.
  4. Performs clipped surrogate policy optimization with an explicit KL penalty to a
     frozen reference policy ``pi_ref`` (Schulman's unbiased k3 KL estimator).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

from deepkedi.data.synthetic_tasks import execute_tool
from deepkedi.models import DeepKediForCausalLM
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.rocm_utils import get_autocast_ctx, get_device, save_checkpoint, seed_everything


@dataclass
class GRPOConfig:
    steps: int = 24
    prompts_per_step: int = 2
    group_size: int = 4
    max_new_tokens: int = 96
    temperature: float = 0.85
    top_p: float = 0.95
    lr: float = 3e-5
    kl_coef: float = 0.04
    clip_eps: float = 0.2
    grad_clip: float = 1.0
    dtype: str = "bf16"
    seed: int = 42
    num_loops: int | None = None


def compute_tool_math_reward(
    raw_completion: str, prompt_item: dict[str, Any], tokenizer: DeepKediTokenizer
) -> dict[str, float]:
    """Verifiable reward function for System + Thinking + Tool-Call RL.

    Reward breakdown (max 1.0):
      - +0.20: Valid structural tags (balanced ``<|think|>``, balanced ``<|tool_call|>``)
      - +0.20: Includes non-empty ``<|think|>`` reasoning trace
      - +0.30: Correct tool usage decision (calls right tool with valid JSON when needed,
               or refrains from calling tools when explicitly asked not to)
      - +0.30: Exact verifiable answer (either direct answer matches expected_answer OR
               live execution of the model's emitted tool call produces expected_answer!)
    """
    parsed = tokenizer.parse_output(raw_completion)
    non_empty = len(raw_completion.replace("<|im_end|>", "").replace("<|eos|>", "").strip()) > 0
    r_format = 0.20 if (parsed.format_valid and non_empty) else 0.0
    r_think = 0.20 if (parsed.thinking is not None and len(parsed.thinking) >= 4) else 0.0

    expected_tool = prompt_item.get("expected_tool")
    expected_ans = str(prompt_item.get("expected_answer", "")).strip()

    r_tool = 0.0
    r_answer = 0.0

    if expected_tool is not None:
        # Task expects a tool call
        if len(parsed.tool_calls) >= 1:
            tc = parsed.tool_calls[0]
            if tc.name == expected_tool:
                r_tool = 0.30
                # Execute the emitted tool live in our verifiable sandbox!
                tool_out = execute_tool(tc.name, tc.arguments)
                if tool_out.strip() == expected_ans:
                    r_answer = 0.30
    else:
        # Task explicitly requested answering without a tool
        if len(parsed.tool_calls) == 0:
            r_tool = 0.30
        # Check whether the exact answer integer/string appears in the visible answer
        nums = re.findall(r"-?\d+(?:\.\d+)?", parsed.content)
        if expected_ans in nums or parsed.content.strip() == expected_ans:
            r_answer = 0.30

    total = r_format + r_think + r_tool + r_answer
    return {
        "total": total,
        "format": r_format,
        "think": r_think,
        "tool": r_tool,
        "answer": r_answer,
    }


def _sequence_token_logprobs(
    model: DeepKediForCausalLM,
    full_ids: torch.Tensor,
    prompt_len: int,
    dtype_name: str,
    num_loops: int | None = None,
) -> torch.Tensor:
    """Compute per-token log-probabilities over the completion slice ``[prompt_len:]``."""
    device = full_ids.device
    with get_autocast_ctx(dtype_name, device):
        out = model(full_ids[:, :-1], num_loops=num_loops)
    logits = out.logits[:, prompt_len - 1 :, :].float()  # [B, C, V]
    targets = full_ids[:, prompt_len:]  # [B, C]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return token_lp


class GRPOTrainer:
    """Self-contained GRPO RL trainer for DeepKedi models."""

    def __init__(
        self,
        model: DeepKediForCausalLM,
        tokenizer: DeepKediTokenizer,
        cfg: GRPOConfig,
        reward_fn: Callable[[str, dict[str, Any], DeepKediTokenizer], dict[str, float]] = compute_tool_math_reward,
    ) -> None:
        self.cfg = cfg
        self.device = get_device()
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn

        # Use exact dropless MoE dispatch + frozen expert_bias during RL so train & ref logprobs match exactly!
        for mod in self.model.modules():
            if hasattr(mod, "exact_dispatch_in_train"):
                mod.exact_dispatch_in_train = True

        # Frozen reference policy for KL regularization (bf16 cuts VRAM & speeds up KL pass)
        self.ref_model = copy.deepcopy(self.model).to(self.device)
        if cfg.dtype == "bf16" and self.device.type == "cuda":
            self.ref_model = self.ref_model.to(torch.bfloat16)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01)

    def train(
        self,
        prompts: list[dict[str, Any]],
        output_dir: str | Path,
        verbose: bool = True,
    ) -> dict[str, Any]:
        seed_everything(self.cfg.seed)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stop_ids = {self.tokenizer.im_end_id, self.tokenizer.eos_id}

        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for step in range(1, self.cfg.steps + 1):
            # Gentle cosine LR decay down to 10% of initial RL lr
            prog = (step - 1) / max(self.cfg.steps - 1, 1)
            import math as _math
            cur_lr = self.cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + _math.cos(_math.pi * prog)))
            for g in self.optimizer.param_groups:
                g["lr"] = cur_lr
            self.optimizer.zero_grad(set_to_none=True)
            step_rewards: list[float] = []
            step_format_rates: list[float] = []
            step_ans_rates: list[float] = []
            step_kl_vals: list[float] = []
            step_pg_loss = 0.0
            valid_groups = 0

            for p_offset in range(self.cfg.prompts_per_step):
                item = prompts[((step - 1) * self.cfg.prompts_per_step + p_offset) % len(prompts)]
                prompt_str = self.tokenizer.render_chat(
                    item["messages"],
                    tools=item.get("tools"),
                    add_generation_prompt=True,
                    prefill_thinking=False,
                    add_bos=True,
                )
                prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
                prompt_len = len(prompt_ids)
                batch_prompts = torch.tensor(
                    [prompt_ids] * self.cfg.group_size, dtype=torch.long, device=self.device
                )

                # 1. Sample G rollouts (under autocast for 2x faster ROCm/CUDA decoding)
                self.model.eval()
                with torch.no_grad(), get_autocast_ctx(self.cfg.dtype, self.device):
                    gen_ids = self.model.generate(
                        batch_prompts,
                        max_new_tokens=self.cfg.max_new_tokens,
                        temperature=self.cfg.temperature,
                        top_p=self.cfg.top_p,
                        stop_token_ids=stop_ids,
                        num_loops=self.cfg.num_loops,
                    )
                if gen_ids.size(1) <= prompt_len:
                    continue

                comp_ids = gen_ids[:, prompt_len:]  # [G, C]
                # Mask out padding tokens after EOS/im_end
                comp_mask = (comp_ids != self.tokenizer.pad_id).float()
                if comp_mask.sum().item() < 1.0:
                    continue

                # 2. Score rollouts with verifiable reward function
                rewards: list[float] = []
                for g_idx in range(self.cfg.group_size):
                    raw_text = self.tokenizer.decode(comp_ids[g_idx].tolist(), skip_special_tokens=False)
                    r_dict = self.reward_fn(raw_text, item, self.tokenizer)
                    rewards.append(r_dict["total"])
                    step_format_rates.append(1.0 if r_dict.get("format", 0.0) > 0 else 0.0)
                    step_ans_rates.append(1.0 if r_dict.get("answer", r_dict.get("task", 0.0)) >= 0.30 else 0.0)

                r_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
                step_rewards.extend(rewards)
                adv = (r_tensor - r_tensor.mean()) / (r_tensor.std() + 1e-6)  # [G]

                # 3. Compute old & reference logprobs (detached), then current policy logprobs (with grad)
                with torch.no_grad():
                    ref_lp = _sequence_token_logprobs(
                        self.ref_model, gen_ids, prompt_len, self.cfg.dtype, num_loops=self.cfg.num_loops
                    )
                    old_lp = _sequence_token_logprobs(
                        self.model, gen_ids, prompt_len, self.cfg.dtype, num_loops=self.cfg.num_loops
                    )

                self.model.train()
                cur_lp = _sequence_token_logprobs(
                    self.model, gen_ids, prompt_len, self.cfg.dtype, num_loops=self.cfg.num_loops
                )

                ratio = torch.exp((cur_lp - old_lp).clamp(-10.0, 10.0))
                adv_exp = adv.unsqueeze(-1)
                surr1 = ratio * adv_exp
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_exp
                pg_obj = torch.minimum(surr1, surr2)

                # Unbiased k3 KL estimator: exp(ref - cur) - (ref - cur) - 1 >= 0
                log_ratio_ref = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

                token_loss = -(pg_obj - self.cfg.kl_coef * kl) * comp_mask
                loss = token_loss.sum() / (comp_mask.sum().clamp(min=1.0) * self.cfg.prompts_per_step)
                loss.backward()

                step_pg_loss += float(loss.item())
                step_kl_vals.append(float(((kl * comp_mask).sum() / comp_mask.sum().clamp(min=1.0)).item()))
                valid_groups += 1

            if valid_groups > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

            rec = {
                "step": step,
                "mean_reward": round(sum(step_rewards) / max(len(step_rewards), 1), 4),
                "format_valid_rate": round(sum(step_format_rates) / max(len(step_format_rates), 1), 4),
                "answer_acc": round(sum(step_ans_rates) / max(len(step_ans_rates), 1), 4),
                "mean_kl": round(sum(step_kl_vals) / max(len(step_kl_vals), 1), 5),
                "loss": round(step_pg_loss, 4),
            }
            history.append(rec)
            if verbose and (step == 1 or step % 4 == 0 or step == self.cfg.steps):
                el_m = (time.perf_counter() - t0) / 60.0
                print(
                    f"  [GRPO] step {step:3d}/{self.cfg.steps} | reward={rec['mean_reward']:.3f} | "
                    f"fmt={rec['format_valid_rate']:.2f} | ans_acc={rec['answer_acc']:.2f} | "
                    f"kl={rec['mean_kl']:.4f} | {el_m:.1f}m",
                    flush=True,
                )
            if step % 25 == 0 and step < self.cfg.steps:
                save_checkpoint(self.model, out_dir / "latest", extra_meta={"grpo_step": step})

        wall_s = time.perf_counter() - t0
        ckpt = save_checkpoint(self.model, out_dir / "checkpoint_grpo")
        summary = {
            "config": asdict(self.cfg),
            "wall_seconds": round(wall_s, 2),
            "initial_reward": history[0]["mean_reward"] if history else 0.0,
            "final_reward": history[-1]["mean_reward"] if history else 0.0,
            "best_reward": max((h["mean_reward"] for h in history), default=0.0),
            "final_format_rate": history[-1]["format_valid_rate"] if history else 0.0,
            "final_answer_acc": history[-1]["answer_acc"] if history else 0.0,
            "history": history,
            "checkpoint_dir": str(ckpt),
        }
        (out_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
