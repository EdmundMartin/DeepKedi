# Local ROCm Image/Text Dual-Encoder Training on AMD Radeon 890M (Phase 1)
# Supports pure from-scratch SigLIP + MRL or optional teacher distillation.
#
# Examples (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   # 1. Inspect preset sizes & VLM token counts:
#   powershell -ExecutionPolicy Bypass -File .\run_local_embed.ps1 -ListPresets
#
#   # 2. Fast local sanity run on synthetic visual concepts (~1-2 min):
#   powershell -ExecutionPolicy Bypass -File .\run_local_embed.ps1 -Preset nano -Dataset synthetic -MaxSteps 200
#
#   # 3. Train small (~76M) encoder on Flickr8k (from scratch, GradCache eff BS=256):
#   powershell -ExecutionPolicy Bypass -File .\run_local_embed.ps1 -Preset small -Dataset hf -HfDataset "jxie/flickr8k" -CaptionCol "caption_0" -Epochs 15
#
#   # 4. Same run WITH zero-VRAM offline teacher distillation from SigLIP-2:
#   powershell -ExecutionPolicy Bypass -File .\run_local_embed.ps1 -Preset small -Dataset hf -HfDataset "jxie/flickr8k" -CaptionCol "caption_0" -Teacher "google/siglip2-base-patch16-224" -PrecomputeCache -Epochs 15

param(
    [switch]$ListPresets,
    [string]$Preset = "small",
    [string]$Dataset = "synthetic",
    [string]$HfDataset = "jxie/flickr8k",
    [string]$CaptionCol = "caption_0",
    [string]$ImageCol = "image",
    [int]$MaxSamples = 10000,
    [int]$ValSamples = 500,
    [string]$TrainManifest = "",
    [string]$ValManifest = "",
    [string]$Teacher = "",
    [switch]$PrecomputeCache,
    [string]$InitTextEmbFrom = "",
    [string]$OutputDir = "",
    [int]$Epochs = 10,
    [int]$MaxSteps = 0,
    [int]$MicroBatchSize = 32,
    [int]$EffectiveBatchSize = 256,
    [string]$Optimizer = "adamw",
    [string]$Lr = "5e-4",
    [switch]$GradCheckpointing,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:TOKENIZERS_PARALLELISM = "true"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if ($ListPresets) {
    & $Python -u -m deepkedi.scripts.train_local_embed --list-presets
    exit $LASTEXITCODE
}

if (-not $OutputDir) {
    $OutputDir = "checkpoints/deepkedi_embed_$Preset"
}

$ArgsList = @(
    "-u", "-m", "deepkedi.scripts.train_local_embed",
    "--preset", $Preset,
    "--dataset", $Dataset,
    "--output-dir", $OutputDir,
    "--epochs", "$Epochs",
    "--micro-batch-size", "$MicroBatchSize",
    "--effective-batch-size", "$EffectiveBatchSize",
    "--optimizer", $Optimizer,
    "--lr", $Lr,
    "--dtype", "bf16"
)

if ($MaxSteps -gt 0) {
    $ArgsList += @("--max-steps", "$MaxSteps")
}
if ($Dataset -eq "hf") {
    $ArgsList += @(
        "--hf-dataset", $HfDataset,
        "--image-col", $ImageCol,
        "--caption-col", $CaptionCol,
        "--max-samples", "$MaxSamples",
        "--val-samples", "$ValSamples"
    )
}
if ($Dataset -eq "local") {
    if ($TrainManifest) { $ArgsList += @("--train-manifest", $TrainManifest) }
    if ($ValManifest) { $ArgsList += @("--val-manifest", $ValManifest) }
}
if ($Teacher) {
    $ArgsList += @("--teacher", $Teacher)
    if ($PrecomputeCache) {
        $ArgsList += "--precompute-teacher-cache"
    }
}
if ($InitTextEmbFrom) {
    $ArgsList += @("--init-text-emb-from", $InitTextEmbFrom)
}
if ($GradCheckpointing) {
    $ArgsList += "--grad-checkpointing"
}
if ($Resume) {
    $ArgsList += "--resume"
}

& $Python @ArgsList
