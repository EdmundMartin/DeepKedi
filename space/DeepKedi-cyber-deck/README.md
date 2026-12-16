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
  - edededdy/DeepKedi-216M-A98M-Instruct
---

# ⚡ DeepKedi Cyber Deck

A futuristic, 100% in-browser **Cyber Cat neural terminal** for chatting with **DeepKedi**, a family of DeepSeek-V3-style **Multi-Head Latent Attention (MLA) + Mixture-of-Experts** language models trained from scratch.

Everything runs **locally inside your browser** via [wllama](https://github.com/ngxson/wllama) (`llama.cpp` compiled to WebAssembly): the GGUF model downloads once from Hugging Face and caches in your browser, and nothing you type leaves your device.

### Features
- **Multiple GGUF Quants**: switch between `Q8_0` (`220 MB`, recommended), `Q5_0` (`143 MB`), `Q4_0` (`117 MB`, fastest download), and full `F16` (`413 MB`).
- **Clean Chat & Python Coding (Default)**: Tool Sandbox defaults to **OFF** so general chat, science, and Python prompts run with zero system-prompt overhead (matching LM Studio 1:1).
- **Verified 2-Turn Live Tool Sandbox**: click any green `🛠` prompt (or toggle Tool Sandbox ON) to watch DeepKedi emit `<|think|>` + `<|tool_call|>`, execute `calculator`, `unit_convert`, or `string_stats` right in your browser, read back `<|tool_response|>`, and synthesize the final answer!
- **Real-Time Telemetry**: live `tok/s`, context meter (`2,048` tokens), and active parameter readout (`97.6M / 215.6M`).

Training code: [EdmundMartin/DeepKedi](https://github.com/EdmundMartin/DeepKedi) · Base model: [edededdy/DeepKedi-216M-A98M-base](https://huggingface.co/edededdy/DeepKedi-216M-A98M-base) · Instruct model: [edededdy/DeepKedi-216M-A98M-Instruct](https://huggingface.co/edededdy/DeepKedi-216M-A98M-Instruct).
