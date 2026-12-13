"""CLI: End-to-End Post-Training Verification (Pretrained -> SFT -> GRPO RL).

Demonstrates:
  1. Loading a pretrained DeepKedi checkpoint (Looped or Non-Looped).
  2. Supervised Fine-Tuning (SFT) on multi-turn System + Tools + Thinking + Tool-Call traces
     with exact assistant-only loss masking.
  3. Reinforcement Learning via GRPO with verifiable rewards (tag balance, thinking block,
     live tool execution accuracy, and exact math verification).
  4. Before-vs-After evaluation showing measurable gains from SFT and GRPO RL!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepkedi.data import generate_grpo_math_tool_prompts, generate_tool_sft_dataset
from deepkedi.eval import eval_tool_protocol
from deepkedi.models import DeepKediForCausalLM, build_arch_config
from deepkedi.tokenizer import DeepKediTokenizer
from deepkedi.train import GRPOConfig, GRPOTrainer, run_sft
from deepkedi.train.rocm_utils import clear_gpu_memory, get_device, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepKedi SFT + GRPO RL Post-Training Pipeline")
    parser.add_argument("--checkpoint", type=str, default=None, help="Pretrained checkpoint dir (or trains fresh nano model if omitted).")
    parser.add_argument("--tokenizer-dir", type=str, default="data/fineweb_edu/tokenizer")
    parser.add_argument("--arch", type=str, default="looped_dense")
    parser.add_argument("--scale", type=str, default="nano")
    parser.add_argument("--output-dir", type=str, default="runs/post_train_sft_grpo")
    parser.add_argument("--sft-samples", type=int, default=400)
    parser.add_argument("--sft-epochs", type=int, default=4)
    parser.add_argument("--grpo-steps", type=int, default=20)
    parser.add_argument("--grpo-group", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--dtype", type=str, default="bf16")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    tokenizer = DeepKediTokenizer.from_pretrained(args.tokenizer_dir)
    if args.checkpoint is not None:
        print(f"[PostTrain] Loading pretrained checkpoint from {args.checkpoint}...")
        model = load_checkpoint(args.checkpoint, device=device)
        if model.cfg.vocab_size != tokenizer.vocab_size:
            model.resize_token_embeddings(tokenizer.vocab_size)
        # Allow RoPE to dynamically extend beyond pretraining seq_len during SFT/RL
        model.cfg.max_seq_len = max(model.cfg.max_seq_len, args.max_length)
    else:
        print(f"[PostTrain] Initializing fresh {args.arch}-{args.scale} model...")
        cfg = build_arch_config(args.arch, scale=args.scale, vocab_size=tokenizer.vocab_size, max_seq_len=args.max_length)
        model = DeepKediForCausalLM(cfg).to(device)

    eval_prompts = generate_grpo_math_tool_prompts(n_samples=32, seed=2026)

    print("\n--- 1. Baseline (Pre-SFT) Evaluation ---")
    pre_sft_eval = eval_tool_protocol(model, tokenizer, eval_prompts)
    print(json.dumps({k: v for k, v in pre_sft_eval.items() if k != "samples"}, indent=2))

    print("\n--- 2. Supervised Fine-Tuning (System + Thinking + Tool Calls) ---")
    sft_data = generate_tool_sft_dataset(n_samples=args.sft_samples, seed=77)
    sft_res = run_sft(
        model,
        tokenizer,
        sft_data,
        output_dir=out_dir / "sft",
        epochs=args.sft_epochs,
        batch_size=8,
        grad_accum_steps=2,
        lr=4e-4,
        max_length=args.max_length,
        dtype_name=args.dtype,
    )
    post_sft_eval = eval_tool_protocol(model, tokenizer, eval_prompts)
    print("\n--- Post-SFT Evaluation ---")
    print(json.dumps({k: v for k, v in post_sft_eval.items() if k != "samples"}, indent=2))

    print("\n--- 3. GRPO Reinforcement Learning (Verifiable Tool & Math Rewards) ---")
    clear_gpu_memory()
    rl_prompts = generate_grpo_math_tool_prompts(n_samples=128, seed=888)
    grpo_cfg = GRPOConfig(
        steps=args.grpo_steps,
        prompts_per_step=2,
        group_size=args.grpo_group,
        max_new_tokens=96,
        temperature=0.8,
        lr=3e-5,
        kl_coef=0.04,
        dtype=args.dtype,
    )
    trainer = GRPOTrainer(model, tokenizer, grpo_cfg)
    grpo_res = trainer.train(rl_prompts, output_dir=out_dir / "grpo", verbose=True)

    post_rl_eval = eval_tool_protocol(model, tokenizer, eval_prompts)
    print("\n--- Post-GRPO Evaluation ---")
    print(json.dumps({k: v for k, v in post_rl_eval.items() if k != "samples"}, indent=2))

    full_summary = {
        "pre_sft": pre_sft_eval,
        "sft": sft_res.to_dict(),
        "post_sft": post_sft_eval,
        "grpo": grpo_res,
        "post_grpo": post_rl_eval,
    }
    (out_dir / "post_train_report.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete SFT + GRPO report to {out_dir / 'post_train_report.json'}")


if __name__ == "__main__":
    main()
