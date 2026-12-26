"""Run local ROCm GRPO RL on DeepKedi-216M-A98M-Instruct (SFT -> GRPO) with Before/After eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import torch

from deepkedi.data.grpo_tasks import compute_multidomain_reward, generate_multidomain_grpo_prompts
from deepkedi.data.synthetic_tasks import generate_grpo_math_tool_prompts
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train.grpo import GRPOConfig, GRPOTrainer, compute_tool_math_reward
from deepkedi.train.rocm_utils import configure_rocm_env, get_autocast_ctx, get_device, load_checkpoint


@torch.no_grad()
def evaluate_verifiable_prompts(
    model,
    tok: DeepKediTokenizer,
    prompts: list[dict[str, Any]],
    device: torch.device,
    dtype_name: str = "bf16",
    max_new_tokens: int = 96,
    multidomain: bool = False,
) -> dict[str, Any]:
    model.eval()
    stop_ids = {tok.im_end_id, tok.eos_id}
    rfn = compute_multidomain_reward if multidomain else compute_tool_math_reward
    totals = {"total": 0.0, "format": 0.0, "think": 0.0, "tool": 0.0, "answer": 0.0, "task": 0.0}
    per_domain: dict[str, list[float]] = {}
    samples = []
    for i, item in enumerate(prompts):
        p_str = tok.render_chat(
            item["messages"], tools=item.get("tools"), add_generation_prompt=True, add_bos=True
        )
        p_ids = tok.encode(p_str, add_special_tokens=False)
        x = torch.tensor([p_ids], dtype=torch.long, device=device)
        with get_autocast_ctx(dtype_name, device):
            gen = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                stop_token_ids=stop_ids,
            )
        comp = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=False)
        r = rfn(comp, item, tok)
        for k in totals:
            totals[k] += r.get(k, 0.0)
        dom = item.get("domain", "tool")
        per_domain.setdefault(dom, []).append(r["total"])
        if i < 6:
            samples.append(
                {
                    "domain": dom,
                    "user": item["messages"][-1].content,
                    "expected_tool": item.get("expected_tool"),
                    "expected_answer": item.get("expected_answer"),
                    "completion": comp,
                    "reward": r,
                }
            )
    n = max(len(prompts), 1)
    if multidomain:
        return {
            "n": len(prompts),
            "mean_reward": round(totals["total"] / n, 4),
            "format_valid_rate": round((totals["format"] / 0.15) / n, 4),
            "think_rate": round((totals["think"] / 0.15) / n, 4),
            "task_score": round((totals["task"] / 0.70) / n, 4),
            "per_domain_reward": {d: round(sum(v) / len(v), 4) for d, v in sorted(per_domain.items())},
            "samples": samples,
        }
    return {
        "n": len(prompts),
        "mean_reward": round(totals["total"] / n, 4),
        "format_valid_rate": round((totals["format"] / 0.20) / n, 4),
        "think_rate": round((totals["think"] / 0.20) / n, 4),
        "tool_decision_rate": round((totals["tool"] / 0.30) / n, 4),
        "answer_acc": round((totals["answer"] / 0.30) / n, 4),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local GRPO RL on DeepKedi-216M-A98M-Instruct.")
    parser.add_argument("--sft-checkpoint", type=str, default="checkpoints/deepkedi_216m_instruct/checkpoint_sft")
    parser.add_argument("--tokenizer-dir", type=str, default="checkpoints/deepkedi_216m_instruct/tokenizer")
    parser.add_argument("--output-dir", type=str, default="checkpoints/deepkedi_216m_instruct/grpo")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--eval-size", type=int, default=32)
    parser.add_argument("--train-prompts", type=int, default=400)
    parser.add_argument("--multidomain", action="store_true", help="Use 6-domain verifiable GRPO suite (Tools, Math, MBPP Code, IFEval, Logic, Reading).")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    configure_rocm_env(enable_experimental_sdpa=True)
    device = get_device()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = DeepKediTokenizer.from_pretrained(args.tokenizer_dir)
    if not (out_dir / "tokenizer" / "tokenizer.json").exists():
        shutil.copytree(args.tokenizer_dir, out_dir / "tokenizer", dirs_exist_ok=True)

    print(f"[Local GRPO] Loading SFT checkpoint {args.sft_checkpoint} onto {device}...", flush=True)
    model = load_checkpoint(args.sft_checkpoint, device=device)
    model.grad_checkpointing = args.grad_checkpointing

    if args.multidomain:
        train_prompts = generate_multidomain_grpo_prompts(n_samples=args.train_prompts, seed=args.seed)
        eval_prompts = generate_multidomain_grpo_prompts(n_samples=args.eval_size, seed=args.seed + 999)
        rfn = compute_multidomain_reward
    else:
        train_prompts = generate_grpo_math_tool_prompts(n_samples=256, seed=args.seed)
        eval_prompts = generate_grpo_math_tool_prompts(n_samples=args.eval_size, seed=args.seed + 999)
        rfn = compute_tool_math_reward

    print(f"\n=== [1/3] Pre-GRPO Verifiable Evaluation ({len(eval_prompts)} held-out prompts) ===", flush=True)
    pre_eval = evaluate_verifiable_prompts(
        model, tok, eval_prompts, device, args.dtype, args.max_new_tokens, multidomain=args.multidomain
    )
    if args.multidomain:
        print(
            f"  Pre-GRPO  | reward={pre_eval['mean_reward']:.3f} | fmt={pre_eval['format_valid_rate']:.1%} | "
            f"task={pre_eval['task_score']:.1%} | per_dom={pre_eval['per_domain_reward']}",
            flush=True,
        )
    else:
        print(
            f"  Pre-GRPO  | reward={pre_eval['mean_reward']:.3f} | fmt={pre_eval['format_valid_rate']:.1%} | "
            f"think={pre_eval['think_rate']:.1%} | tool={pre_eval['tool_decision_rate']:.1%} | ans={pre_eval['answer_acc']:.1%}",
            flush=True,
        )

    print(
        f"\n=== [2/3] Running GRPO RL ({args.steps} steps, P={args.prompts_per_step}, G={args.group_size}, lr={args.lr:.1e}, kl={args.kl_coef}, multidomain={args.multidomain}) ===",
        flush=True,
    )
    grpo_cfg = GRPOConfig(
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        temperature=0.85,
        top_p=0.95,
        lr=args.lr,
        kl_coef=args.kl_coef,
        dtype=args.dtype,
        seed=args.seed,
    )
    trainer = GRPOTrainer(model, tok, grpo_cfg, reward_fn=rfn)
    grpo_summary = trainer.train(train_prompts, output_dir=out_dir, verbose=True)

    print(f"\n=== [3/3] Post-GRPO Verifiable Evaluation ({len(eval_prompts)} held-out prompts) ===", flush=True)
    post_eval = evaluate_verifiable_prompts(
        model, tok, eval_prompts, device, args.dtype, args.max_new_tokens, multidomain=args.multidomain
    )
    if args.multidomain:
        print(
            f"  Post-GRPO | reward={post_eval['mean_reward']:.3f} | fmt={post_eval['format_valid_rate']:.1%} | "
            f"task={post_eval['task_score']:.1%} | per_dom={post_eval['per_domain_reward']}",
            flush=True,
        )
    else:
        print(
            f"  Post-GRPO | reward={post_eval['mean_reward']:.3f} | fmt={post_eval['format_valid_rate']:.1%} | "
            f"think={post_eval['think_rate']:.1%} | tool={post_eval['tool_decision_rate']:.1%} | ans={post_eval['answer_acc']:.1%}",
            flush=True,
        )
    print("\n--- Post-GRPO Live Samples ---", flush=True)
    for s in post_eval["samples"]:
        print(f"  USER: {s['user']} (expect tool={s['expected_tool']}, ans={s['expected_answer']})")
        print(f"  OUT : {s['completion'].strip()}")
        print(f"  RWD : {s['reward']}\n", flush=True)

    report = {"pre_grpo": pre_eval, "grpo": grpo_summary, "post_grpo": post_eval}
    rep_path = out_dir / "grpo_before_after.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full GRPO Before/After report to {rep_path}", flush=True)


if __name__ == "__main__":
    main()
