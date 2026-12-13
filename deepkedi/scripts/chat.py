"""Interactive CLI chat for DeepKedi supporting System Prompts, Live Thinking, & Tool Calls."""

from __future__ import annotations

import argparse
import torch

from deepkedi.data.synthetic_tasks import SYSTEM_PROMPT_DEFAULT, TOOL_DEFINITIONS, execute_tool
from deepkedi.tokenizer import DeepKediTokenizer, Message
from deepkedi.train.rocm_utils import get_device, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a trained DeepKedi model (Thinking + Tool Execution).")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer-dir", type=str, required=True)
    parser.add_argument("--system", type=str, default=SYSTEM_PROMPT_DEFAULT)
    parser.add_argument("--num-loops", type=int, default=None, help="Override inference loop count for Looped models.")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    device = get_device()
    tok = DeepKediTokenizer.from_pretrained(args.tokenizer_dir)
    model = load_checkpoint(args.checkpoint, device=device)
    model.eval()
    stop_ids = {tok.im_end_id, tok.eos_id}

    messages: list[Message] = [Message(role="system", content=args.system)]
    print(f"Loaded {model.cfg.name} ({model.cfg.arch_family}) on {device}. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("User> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break
        messages.append(Message(role="user", content=user_input))

        # Allow up to 3 tool-execution turns per user query
        for _ in range(3):
            prompt = tok.render_chat(messages, tools=TOOL_DEFINITIONS, add_generation_prompt=True)
            p_ids = tok.encode(prompt)
            x = torch.tensor([p_ids], dtype=torch.long, device=device)
            gen = model.generate(
                x,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                stop_token_ids=stop_ids,
                num_loops=args.num_loops,
            )
            raw = tok.decode(gen[0, len(p_ids) :].tolist(), skip_special_tokens=False)
            parsed = tok.parse_output(raw)

            if parsed.thinking:
                print(f"\n[Thinking] {parsed.thinking}")
            if parsed.tool_calls:
                messages.append(
                    Message(role="assistant", thinking=parsed.thinking, tool_calls=parsed.tool_calls, content=parsed.content)
                )
                for tc in parsed.tool_calls:
                    out = execute_tool(tc.name, tc.arguments)
                    print(f"[Tool Call] {tc.name}({tc.arguments}) -> {out}")
                    messages.append(Message(role="tool", tool_name=tc.name, content=out))
                continue

            if parsed.content:
                print(f"\nDeepKedi> {parsed.content}\n")
            messages.append(Message(role="assistant", thinking=parsed.thinking, content=parsed.content))
            break


if __name__ == "__main__":
    main()
