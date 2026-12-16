---
title: DeepKedi Cyber Deck
emoji: ⚡
colorFrom: indigo
colorTo: cyan
sdk: static
pinned: false
license: apache-2.0
short_description: In-browser Cyber Cat terminal for DeepKedi MLA-MoE with live thinking & tools
models:
  - edededdy/DeepKedi-216M-A98M-Instruct
---

# ⚡ DeepKedi Cyber Deck

A futuristic, 100% in-browser **Cyber Cat neural terminal** for chatting with **DeepKedi**, a family of DeepSeek-V3-style **Multi-Head Latent Attention (MLA) + Mixture-of-Experts** language models trained from scratch.

Everything runs **locally inside your browser** via [wllama](https://github.com/ngxson/wllama) (`llama.cpp` compiled to WebAssembly): the GGUF model downloads once from Hugging Face and caches in your browser, and nothing you type leaves your device.

### Features
- **Multiple GGUF Quants**: switch between `Q8_0` (`220 MB`, recommended), `Q5_0` (`143 MB`), `Q4_0` (`117 MB`, fastest download), and full `F16` (`413 MB`).
- **Native `<|think|>` Neural Trace UI**: collapses DeepKedi's reasoning traces into sleek expandable neural blocks.
- **Live In-Browser Tool Sandbox**: toggle on to give DeepKedi its GRPO-trained `calculator`, `unit_convert`, and `string_stats` tools — emitted `<|tool_call|>` blocks execute safely right inside the browser!
- **Real-Time Telemetry**: live `tok/s`, context meter (`2,048` tokens), and active parameter readout (`97.6M / 215.6M`).

Training code: [EdmundMartin/DeepKedi](https://github.com/EdmundMartin/DeepKedi) · Base model: [edededdy/DeepKedi-216M-A98M-base](https://huggingface.co/edededdy/DeepKedi-216M-A98M-base) · Instruct model: [edededdy/DeepKedi-216M-A98M-Instruct](https://huggingface.co/edededdy/DeepKedi-216M-A98M-Instruct).
