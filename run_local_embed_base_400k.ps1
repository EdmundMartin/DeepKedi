# Local ROCm Training: DeepKedi-Embed-Base (161M total / 93M vision, d=768)
# Trained on Milestone 2 (400K) 4-Pillar Mix with Zero-VRAM SigLIP-2 So400m Distillation!
#
# Tuned for maximum safe throughput on AMD Radeon 890M (15.4 GB VRAM):
#   - Preset: base (d_vis=768 matches DeepKedi-404M-A149M d_model=768, 256x256 -> 64 VLM tokens)
#   - Single-pass BS=128 + grad-checkpointing (~4.6 GB peak VRAM, ~5.3 pairs/s, 2x fwd vs 3x with GradCache)
#   - Read-only SVD warm-start of text embeddings from DeepKedi-404M-A149M-Base-Preview
#   - Tracks held-out retrieval R@1/R@5 separately on COCO (photo), DOCCI (spatial), and TextCaps (OCR)
#   - Auto-saves every 400 steps + on Ctrl+C; resume anytime with -Resume
#
# Usage (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   powershell -ExecutionPolicy Bypass -File .\run_local_embed_base_400k.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_local_embed_base_400k.ps1 -Resume

param(
    [string]$MixDir = "data/embed_4pillar_400k",
    [string]$OutputDir = "checkpoints/deepkedi_embed_base_400k",
    [string]$TokenizerDir = "release/DeepKedi-404M-A149M-Base-Preview",
    [string]$InitTextEmbFrom = "release/DeepKedi-404M-A149M-Base-Preview",
    [int]$Epochs = 8,
    [int]$MicroBatchSize = 128,
    [int]$EffectiveBatchSize = 128,
    [string]$Optimizer = "adamw",
    [string]$Lr = "8e-4",
    [string]$MuonLr = "1.5e-3",
    [int]$WarmupSteps = 500,
    [string]$DistillWeight = "2.0",
    [string]$DistillTemp = "0.02",
    [switch]$NoGradCheckpointing,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:TOKENIZERS_PARALLELISM = "true"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$ArgsList = @(
    "-u", "-m", "deepkedi.scripts.train_local_embed",
    "--preset", "base",
    "--dataset", "mix",
    "--mix-dir", $MixDir,
    "--tokenizer-dir", $TokenizerDir,
    "--output-dir", $OutputDir,
    "--epochs", "$Epochs",
    "--micro-batch-size", "$MicroBatchSize",
    "--effective-batch-size", "$EffectiveBatchSize",
    "--no-grad-cache",
    "--optimizer", $Optimizer,
    "--lr", $Lr,
    "--muon-lr", $MuonLr,
    "--warmup-steps", "$WarmupSteps",
    "--distill-weight", $DistillWeight,
    "--distill-temp", $DistillTemp,
    "--distill-rel-weight", "1.0",
    "--distill-feat-weight", "2.0",
    "--dtype", "bf16",
    "--eval-interval", "200",
    "--eval-max-samples", "1500",
    "--save-interval", "50",
    "--log-interval", "5"
)

if (-not $NoGradCheckpointing) {
    $ArgsList += "--grad-checkpointing"
}
if ($InitTextEmbFrom -and (Test-Path $InitTextEmbFrom)) {
    $ArgsList += @("--init-text-emb-from", $InitTextEmbFrom)
}
if ($Resume) {
    $ArgsList += "--resume"
}

& $Python @ArgsList
