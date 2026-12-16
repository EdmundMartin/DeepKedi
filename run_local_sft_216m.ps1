# Local Full ~4h Packed SFT on AMD Radeon 890M for DeepKedi-216M-A98M-base -> Instruct ($0.00!)
# Uses B=2, T=1024 packed, GA=16 (32,768 tok/opt-step, ~5.9 GB peak VRAM, ~1,070 tok/s).
# Auto-saves every 50 steps + on Ctrl+C; resume anytime with -Resume.
#
# Usage (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   powershell -ExecutionPolicy Bypass -File .\run_local_sft_216m.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_local_sft_216m.ps1 -Resume

param(
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:TOKENIZERS_PARALLELISM = "true"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$ArgsList = @(
    "-u", "-m", "deepkedi.scripts.run_local_sft",
    "--base-checkpoint", "checkpoints/deepkedi_216m_s2/checkpoint_anneal_final",
    "--tokenizer-dir", "checkpoints/deepkedi_216m_s2/tokenizer",
    "--output-dir", "checkpoints/deepkedi_216m_instruct",
    "--cache-path", "data/sft_mix_20k.json",
    "--n-smoltalk", "7000",
    "--n-tulu3", "4000",
    "--n-code", "4000",
    "--n-tools", "3000",
    "--n-think-synth", "2000",
    "--epochs", "2",
    "--batch-size", "2",
    "--grad-accum", "16",
    "--max-length", "1024",
    "--lr", "5e-5",
    "--dtype", "bf16",
    "--save-every", "50",
    "--eval-every", "50"
)
if ($Resume) {
    $ArgsList += "--resume"
}

& $Python @ArgsList
