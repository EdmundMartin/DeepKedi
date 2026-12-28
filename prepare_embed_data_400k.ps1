# Prepare Milestone 2 (400K) 4-Pillar Image/Text Mix + Resumable SigLIP-2 So400m Offline Cache
#
# Pillars (45% Dense Recaptioned Web / 25% Human Multi-Caption / 15% Spatial DOCCI+LN / 15% OCR+Charts+Docs):
#   - ~390,400 unique JPEGs (~11-14 GB SSD, sharded <=1000/dir for NTFS speed)
#   - 400,000 effective training rows (DOCCI 2x upsampled via shared cache_idx)
#   - 1,500 held-out 3-domain validation pairs (500 COCO-2017 + 500 DOCCI Test + 500 TextCaps)
#   - ~1.7 GB float16 memmap teacher cache from google/siglip2-so400m-patch16-256 (0 VRAM during training!)
#
# Safe to Ctrl+C anytime and re-run to resume both source downloads and teacher caching!
#
# Usage (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   # Preview exact mix & disk estimates:
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_data_400k.ps1 -Summary
#
#   # Run full Milestone 2 data prep + SigLIP-2 offline cache:
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_data_400k.ps1
#
#   # Or only download images first (skip teacher cache until later):
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_data_400k.ps1 -SkipTeacherCache

param(
    [switch]$Summary,
    [string]$Preset = "milestone2_400k",
    [string]$OutputDir = "data/embed_4pillar_400k",
    [string]$Teacher = "google/siglip2-so400m-patch16-256",
    [int]$TeacherBatchSize = 64,
    [switch]$SkipTeacherCache
)

$ErrorActionPreference = "Stop"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:TOKENIZERS_PARALLELISM = "true"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if ($Summary) {
    & $Python -u -m deepkedi.scripts.prepare_embed_datamix --preset $Preset --summary
    exit $LASTEXITCODE
}

$ArgsList = @(
    "-u", "-m", "deepkedi.scripts.prepare_embed_datamix",
    "--preset", $Preset,
    "--output-dir", $OutputDir,
    "--teacher", $Teacher,
    "--teacher-batch-size", "$TeacherBatchSize",
    "--dtype", "bf16"
)

if ($SkipTeacherCache) {
    $ArgsList += "--skip-teacher-cache"
}

& $Python @ArgsList
