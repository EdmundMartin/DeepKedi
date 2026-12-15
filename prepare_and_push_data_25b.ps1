# Build the 25B-token V2 4-domain DeepKedi dataset (21B Stage 1 + 4B Stage 2) LOCALLY for $0.00
# on your 24-thread Ryzen CPU using parallel prefetch + multi-threaded Rust encode_batch,
# then upload once to a private HuggingFace dataset repo (default: edededdy/deepkedi-data-25b).
#
# Mix highlights (V2 25B):
#   Stage 1 (21.0B): 42% FineWeb-Edu 100BT + 6% Wikipedia + 20% Science (Cosmopedia-v2/OpenStax)
#                    + 16% Code (CodeParrot/OpenCodeInstruct/CodeFeedback) + 16% Math (FineMath-4+/InfiWebMath-4+)
#   Stage 2 ( 4.0B): 22% FineWeb-Edu 100BT + 6% Wikipedia + 16% Chat (SmolTalk/Tulu-3)
#                    + 20% Science (OpenStax/Stanford/Khan) + 18% Code + 18% Math
#
# Disk footprint: 25B tokens x 2 bytes (uint16) = 50.0 GB (500M tok/shard -> 42 + 8 = 50 shards).
#
# Usage (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   powershell -ExecutionPolicy Bypass -File .\prepare_and_push_data_25b.ps1
#   powershell -ExecutionPolicy Bypass -File .\prepare_and_push_data_25b.ps1 -SkipPush

param(
    [long]$Stage1Tokens = 21000000000,
    [long]$Stage2Tokens = 4000000000,
    [string]$OutRoot = "data\deepkedi_mix25b",
    [string]$DataRepo = "edededdy/deepkedi-data-25b",
    [string]$TokenizerDir = "checkpoints\deepkedi_216m_s2\tokenizer",
    [switch]$SkipPush
)

$ErrorActionPreference = "Stop"
$env:TOKENIZERS_PARALLELISM = "true"
$env:HF_HUB_ENABLE_HF_TRANSFER = "1"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$HfCli = "C:\Users\edmar\Documents\DeepseekStyleMOE\venv\Scripts\hf.exe"
$Stage1Dir = Join-Path $OutRoot "stage1"
$Stage2Dir = Join-Path $OutRoot "stage2"

$TokArgs = @()
if ($TokenizerDir -and (Test-Path (Join-Path $TokenizerDir "tokenizer.json"))) {
    Write-Host "Reusing shared 32K 4-domain DeepKedi tokenizer from $TokenizerDir" -ForegroundColor Green
    $TokArgs = @("--tokenizer-dir", $TokenizerDir)
}

if (-not (Test-Path (Join-Path $Stage1Dir "mix_meta.json"))) {
    Write-Host "=== [1/3] Building Stage 1 V2 Pretraining Mix ($Stage1Tokens tokens, 500M tok/shard) ===" -ForegroundColor Cyan
    & $Python -u -m deepkedi.scripts.prepare_datamix `
        --output-dir $Stage1Dir `
        --mix stage1_v2_25b `
        --train-tokens $Stage1Tokens `
        --val-tokens-per-domain 300000 `
        --tokens-per-shard 500000000 `
        --vocab-size 32768 `
        --bpe-docs-per-domain 5000 @TokArgs
} else {
    Write-Host "=== [1/3] Stage 1 already exists at $Stage1Dir (skipping) ===" -ForegroundColor Yellow
}

if (-not (Test-Path (Join-Path $Stage2Dir "mix_meta.json"))) {
    Write-Host "=== [2/3] Building Stage 2 V2 Annealing Mix ($Stage2Tokens tokens, shared 32K tokenizer) ===" -ForegroundColor Cyan
    & $Python -u -m deepkedi.scripts.prepare_datamix `
        --output-dir $Stage2Dir `
        --mix stage2_v2_25b `
        --train-tokens $Stage2Tokens `
        --val-tokens-per-domain 300000 `
        --tokens-per-shard 500000000 `
        --tokenizer-dir (Join-Path $Stage1Dir "tokenizer")
} else {
    Write-Host "=== [2/3] Stage 2 already exists at $Stage2Dir (skipping) ===" -ForegroundColor Yellow
}

if (-not $SkipPush) {
    Write-Host "=== [3/3] Uploading $OutRoot -> private HF dataset repo $DataRepo ===" -ForegroundColor Cyan
    if (Test-Path $HfCli) {
        & $HfCli repo create $DataRepo --type dataset --private --exist-ok
        & $HfCli upload $DataRepo $OutRoot . --repo-type dataset --commit-message "Upload DeepKedi 25B V2 4-domain dataset (21B S1 + 4B S2)"
    } else {
        & $Python -u (Join-Path $PSScriptRoot "cloud.py") push-data $OutRoot --repo $DataRepo
    }
}

Write-Host "`nAll done! Note: add Read access for '$DataRepo' to DK_HF_TOKEN before launching pods." -ForegroundColor Yellow
Write-Host "Launch cheapest Secure Cloud training for DeepKedi-404M-A149M-MLA-MoE:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File .\launch_runpod_404m.ps1 -Stage stage1 -GpuProfile Cheapest"
