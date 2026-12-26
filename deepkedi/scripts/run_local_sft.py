"""Local ROCm/CUDA Supervised Fine-Tuning (SFT) for DeepKedi-216M-A98M-base -> Instruct.

Trains locally on an AMD Radeon 890M (15.4 GB VRAM, ~5.9 GB peak VRAM at B=2, T=1024 packed)
for $0.00 across ~20,000 curated multi-domain conversations:
  - General & Science Chat: SmolTalk (7,000) + Tulu-3 SFT Mixture (4,000)
  - Coding:                 NVIDIA OpenCodeInstruct (4,000)
  - Tool Calling:           NousResearch Hermes Function Calling v1 (3,000)
  - Thinking + Tool Loops:  DeepKedi native <|think|> + <|tool_call|> traces (2,000)

Caches the streamed SFT mixture to ``data/sft_mix_20k.json`` and saves checkpoints every
50 optimizer steps (plus graceful Ctrl+C save) so long local runs can pause & resume anytime.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
from typing import Any

import torch

from deepkedi.data.datamix import load_real_sft_mixture
from deepkedi.data.synthetic_tasks import TOOL_DEFINITIONS, generate_tool_sft_dataset
from deepkedi.tokenizer import DeepKediTokenizer, Message, ToolCall, ToolDefinition
from deepkedi.train.rocm_utils import configure_rocm_env, get_device, load_checkpoint
from deepkedi.train.sft import run_sft


def _serialize_example(ex: dict[str, Any]) -> dict[str, Any]:
    if "raw_text" in ex and ex["raw_text"]:
        return {"raw_text": str(ex["raw_text"])}
    msgs_out = []
    for m in ex["messages"]:
        if isinstance(m, Message):
            d = asdict(m)
        else:
            d = dict(m)
        msgs_out.append(d)
    tools_raw = ex.get("tools")
    tools_out = None
    if tools_raw:
        tools_out = [asdict(t) if isinstance(t, ToolDefinition) else dict(t) for t in tools_raw]
    return {"messages": msgs_out, "tools": tools_out}


def _deserialize_example(obj: dict[str, Any]) -> dict[str, Any]:
    if "raw_text" in obj and obj["raw_text"]:
        return {"raw_text": str(obj["raw_text"])}
    msgs: list[Message] = []
    for m in obj["messages"]:
        tcs = None
        if m.get("tool_calls"):
            tcs = [
                ToolCall(name=tc["name"], arguments=tc.get("arguments", {}))
                for tc in m["tool_calls"]
            ]
        msgs.append(
            Message(
                role=m["role"],
                content=m.get("content", ""),
                thinking=m.get("thinking"),
                tool_calls=tcs,
                tool_name=m.get("tool_name"),
            )
        )
    return {"messages": msgs, "tools": obj.get("tools")}


def _stream_math_cot_examples(n_math_cot: int, seed: int = 42) -> list[dict[str, Any]]:
    """Load GSM8K train split formatted as step-by-step <|think|> + concise final answer."""
    if n_math_cot <= 0:
        return []
    from datasets import load_dataset
    import re

    ds = load_dataset("openai/gsm8k", "main", split="train")
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    out: list[dict[str, Any]] = []
    for idx in idxs:
        row = ds[idx]
        q = str(row.get("question", "")).strip()
        a = str(row.get("answer", "")).strip()
        if "####" not in a or not q:
            continue
        rationale, final = a.rsplit("####", 1)
        rationale = re.sub(r"<<[^>]+>>", "", rationale).strip()
        final = final.strip()
        if len(rationale) < 12 or not final:
            continue
        out.append(
            {
                "messages": [
                    Message(role="system", content="You are DeepKedi, a careful math and reasoning assistant. Think step by step before answering."),
                    Message(role="user", content=q),
                    Message(role="assistant", thinking=rationale, content=f"The final answer is {final}."),
                ],
                "tools": None,
            }
        )
        if len(out) >= n_math_cot:
            break
    return out


def _stream_pretrain_replay_examples(n_replay: int) -> list[dict[str, Any]]:
    """Stream raw prose/textbook/code completions to preserve base benchmark fidelity during SFT."""
    if n_replay <= 0:
        return []
    from datasets import load_dataset

    quotas = [
        ("HuggingFaceFW/fineweb-edu", "sample-100BT", "text", int(round(n_replay * 0.50))),
        ("HuggingFaceTB/cosmopedia", "openstax", "text", int(round(n_replay * 0.25))),
        ("codeparrot/codeparrot-clean", None, "content", n_replay - int(round(n_replay * 0.50)) - int(round(n_replay * 0.25))),
    ]
    out: list[dict[str, Any]] = []
    for repo, cfg, col, target in quotas:
        if target <= 0:
            continue
        cnt = 0
        ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
        for row in ds:
            txt = str(row.get(col, "")).strip()
            if len(txt) < 200:
                continue
            # Keep compact high-signal slice (~1.5K tokens max) so packing stays dense
            out.append({"raw_text": txt[:6000]})
            cnt += 1
            if cnt >= target:
                break
    return out


def load_or_build_sft_cache(
    cache_path: Path,
    n_smoltalk: int,
    n_tulu3: int,
    n_code: int,
    n_tools: int,
    n_think_synth: int,
    n_math_cot: int = 0,
    n_replay: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if cache_path.exists():
        print(f"[Local SFT] Loading cached SFT mixture from {cache_path}...", flush=True)
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        examples = [_deserialize_example(x) for x in raw]
        print(f"[Local SFT] Loaded {len(examples):,} cached examples.", flush=True)
        return examples

    print(
        f"[Local SFT] Streaming multi-domain SFT mix "
        f"(SmolTalk={n_smoltalk:,}, Tulu3={n_tulu3:,}, Code={n_code:,}, "
        f"MathCoT={n_math_cot:,}, HermesTools={n_tools:,}, ThinkTools={n_think_synth:,}, Replay={n_replay:,})...",
        flush=True,
    )
    examples = load_real_sft_mixture(
        n_smoltalk=n_smoltalk,
        n_tulu3=n_tulu3,
        n_code=n_code,
        n_tools=n_tools,
        seed=seed,
    )
    if n_math_cot > 0:
        examples.extend(_stream_math_cot_examples(n_math_cot=n_math_cot, seed=seed + 50))
    if n_think_synth > 0:
        synth = generate_tool_sft_dataset(n_samples=n_think_synth, seed=seed + 100)
        examples.extend(synth)
    if n_replay > 0:
        examples.extend(_stream_pretrain_replay_examples(n_replay=n_replay))

    rng = random.Random(seed)
    rng.shuffle(examples)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [_serialize_example(ex) for ex in examples]
    cache_path.write_text(json.dumps(serialized), encoding="utf-8")
    print(f"[Local SFT] Cached {len(examples):,} examples -> {cache_path}", flush=True)
    return examples


def preview_instruct_samples(model, tok: DeepKediTokenizer, device: torch.device) -> None:
    model.eval()
    print("\n=== Post-SFT Live Chat / Thinking / Tool / Code Preview ===", flush=True)
    probes = [
        (
            "General Chat",
            [
                Message(role="system", content="You are DeepKedi, a concise and helpful assistant."),
                Message(role="user", content="Explain in two sentences why the sky appears blue."),
            ],
            None,
        ),
        (
            "Python Coding",
            [
                Message(role="system", content="You are DeepKedi, an expert coding assistant."),
                Message(role="user", content="Write a Python function `is_anagram(a: str, b: str) -> bool`."),
            ],
            None,
        ),
        (
            "Tool Calling + Thinking",
            [
                Message(role="system", content="You are DeepKedi. Think step by step and use tools when helpful."),
                Message(role="user", content="Calculate (37 * 19) + 145 using the calculator tool."),
            ],
            TOOL_DEFINITIONS,
        ),
    ]
    for title, msgs, tools in probes:
        prompt_text = tok.render_chat(msgs, tools=tools, add_generation_prompt=True, add_bos=True, add_eos=False)
        prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            gen = model.generate(
                x,
                max_new_tokens=160,
                temperature=0.4,
                top_p=0.9,
                repetition_penalty=1.1,
                stop_token_ids={tok.eos_id, tok.im_end_id},
            )
        reply = tok.decode(gen[0, len(prompt_ids) :].tolist(), skip_special_tokens=False)
        print(f"\n--- [{title}] ---\n{reply}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local packed SFT for DeepKedi-216M-A98M-base.")
    parser.add_argument("--base-checkpoint", type=str, default="checkpoints/deepkedi_216m_s2/checkpoint_anneal_final")
    parser.add_argument("--tokenizer-dir", type=str, default="checkpoints/deepkedi_216m_s2/tokenizer")
    parser.add_argument("--output-dir", type=str, default="checkpoints/deepkedi_216m_instruct")
    parser.add_argument("--cache-path", type=str, default="data/sft_mix_20k.json")
    parser.add_argument("--n-smoltalk", type=int, default=7000)
    parser.add_argument("--n-tulu3", type=int, default=4000)
    parser.add_argument("--n-code", type=int, default=4000)
    parser.add_argument("--n-tools", type=int, default=3000)
    parser.add_argument("--n-think-synth", type=int, default=2000)
    parser.add_argument("--n-math-cot", type=int, default=0, help="GSM8K train step-by-step <|think|> math examples.")
    parser.add_argument("--n-replay", type=int, default=0, help="Raw pretraining replay docs (FineWeb-Edu/OpenStax/CodeParrot) to prevent base benchmark regression.")
    parser.add_argument("--val-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preview-only", action="store_true", help="Load checkpoint_sft and run live chat/tool/code previews.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_rocm_env(enable_experimental_sdpa=True)
    device = get_device()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_src = Path(args.tokenizer_dir)
    tok_dst = out_dir / "tokenizer"
    if not (tok_dst / "tokenizer.json").exists():
        shutil.copytree(tok_src, tok_dst, dirs_exist_ok=True)
    tok = DeepKediTokenizer.from_pretrained(tok_dst)

    if args.preview_only:
        sft_ckpt = out_dir / "checkpoint_sft"
        print(f"[Local SFT] Loading {sft_ckpt} onto {device} for preview...", flush=True)
        model = load_checkpoint(sft_ckpt, device=device).to(torch.bfloat16).eval()
        preview_instruct_samples(model, tok, device)
        return

    latest_ckpt = out_dir / "latest"
    load_from = latest_ckpt if (args.resume and (latest_ckpt / "model.safetensors").exists()) else Path(args.base_checkpoint)
    print(f"[Local SFT] Loading weights from {load_from} onto {device}...", flush=True)
    model = load_checkpoint(load_from, device=device)
    model.grad_checkpointing = args.grad_checkpointing

    all_examples = load_or_build_sft_cache(
        cache_path=Path(args.cache_path),
        n_smoltalk=args.n_smoltalk,
        n_tulu3=args.n_tulu3,
        n_code=args.n_code,
        n_tools=args.n_tools,
        n_think_synth=args.n_think_synth,
        n_math_cot=args.n_math_cot,
        n_replay=args.n_replay,
        seed=args.seed,
    )
    # Keep held-out SFT val strictly chat conversations (not raw pretrain replay)
    chat_val = [ex for ex in all_examples if "raw_text" not in ex][: args.val_size]
    val_ids = {id(ex) for ex in chat_val}
    val_examples = chat_val
    train_examples = [ex for ex in all_examples if id(ex) not in val_ids]
    print(
        f"[Local SFT] Train={len(train_examples):,} convs | Val={len(val_examples):,} convs | "
        f"B={args.batch_size}, GA={args.grad_accum}, T={args.max_length} packed, lr={args.lr:.1e}, ep={args.epochs}",
        flush=True,
    )

    res = run_sft(
        model=model,
        tokenizer=tok,
        train_examples=train_examples,
        output_dir=out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        min_lr_ratio=0.05,
        max_length=args.max_length,
        dtype_name=args.dtype,
        train_on_thinking=True,
        pack=True,
        val_examples=val_examples,
        save_every_steps=args.save_every,
        eval_every_steps=args.eval_every,
        log_every_steps=10,
        resume=args.resume,
        seed=args.seed,
        save_final=True,
        verbose=True,
    )
    print(
        f"\n[Local SFT] Complete! steps={res.steps} | loss {res.initial_loss:.4f} -> {res.final_loss:.4f} | "
        f"val={res.final_val_loss} | wall={res.wall_seconds/60:.1f}m | ckpt={res.checkpoint_dir}",
        flush=True,
    )
    if res.checkpoint_dir:
        preview_instruct_samples(model, tok, device)


if __name__ == "__main__":
    main()
