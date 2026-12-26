---
title: DeepKedi Cyber Deck
emoji: ⚡
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
short_description: Cyber Cat browser terminal for DeepKedi MLA-MoE
models:
  - edededdy/DeepKedi-376M-A149M-Instruct
  - edededdy/DeepKedi-376M-A149M-Instruct-GGUF
  - edededdy/DeepKedi-216M-A98M-Instruct
---

# ⚡ DeepKedi Cyber Deck

A futuristic, 100% in-browser **Cyber Cat neural terminal** for chatting with **DeepKedi**, a family of DeepSeek-V3-style **Multi-Head Latent Attention (MLA) + Mixture-of-Experts** language models trained from scratch.

Everything runs **locally inside your browser** via [wllama](https://github.com/ngxson/wllama) (`llama.cpp` compiled to WebAssembly): the GGUF model downloads once from Hugging Face and caches in your browser, and nothing you type leaves your device.

### Features
- **Flagship `376M` & Compact `216M` GGUF Cores**: switch between flagship **`DeepKedi-376M-A149M-Instruct`** (`Q8_0` `382 MB`, `Q5_0` `248 MB`, `Q4_0` `203 MB` — `25B` tokens, `17.1%` HumanEval, `79.6%` SciQ, `24.87` Open SLM II) and compact **`DeepKedi-216M-A98M-Instruct`** (`Q8_0` `220 MB`, `Q4_0` `117 MB`).
- **Clean Chat & Python Coding (Default)**: Tool Sandbox defaults to **OFF** so general chat, science, and Python prompts run with zero system-prompt overhead (matching LM Studio 1:1).
- **Verified 2-Turn Live Tool Sandbox**: click any green `🛠` prompt (or toggle Tool Sandbox ON) to watch DeepKedi emit `<|think|>` + `<|tool_call|>`, execute `calculator`, `unit_convert`, or `string_stats` right in your browser, read back `<|tool_response|>`, and synthesize the final answer!
- **Real-Time Telemetry**: live `tok/s`, context meter (`2,048` tokens), and active parameter readout (`149.2M / 375.7M` or `97.6M / 215.6M`).

Training code: [EdmundMartin/DeepKedi](https://github.com/EdmundMartin/DeepKedi) · Flagship Instruct: [DeepKedi-376M-A149M-Instruct](https://huggingface.co/edededdy/DeepKedi-376M-A149M-Instruct) · Flagship GGUFs: [DeepKedi-376M-A149M-Instruct-GGUF](https://huggingface.co/edededdy/DeepKedi-376M-A149M-Instruct-GGUF) · Base: [DeepKedi-376M-A149M-Base](https://huggingface.co/edededdy/DeepKedi-376M-A149M-Base).
