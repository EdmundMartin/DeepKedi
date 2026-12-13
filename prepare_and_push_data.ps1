# Build the 4-domain DeepKedi dataset (General/Chat, Science, Code, Math) LOCALLY for $0.00
# on your 24-thread Ryzen CPU using parallel prefetch + multi-threaded Rust encode_batch,
# then upload once to your private HuggingFace dataset repo (exact KediTherapist pattern!).
#
# Usage (from PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   powershell -ExecutionPolicy Bypass -File .\prepare_and_push_data.ps1
#
# Custom token counts (default = 5.8B Stage 1 + 1.5B Stage 2 = 7.3B tokens for H100 Secure $20 run):
#   powershell -ExecutionPolicy Bypass -File .\prepare_and_push_data.ps1 -Stage1Tokens 5800000000 -Stage2Tokens 1500000000 -DataRepo edededdy/deepkedi-data-mix4

param(
    [long]$Stage1Tokens = 5800000000,
    [long]$Stage2Tokens = 1500000000,
    [string]$OutRoot = "data\deepkedi_mix4",
    [string]$DataRepo = "edededdy/deepkedi-data-mix4",
    [switch]$SkipPush
)

$ErrorActionPreference = "Stop"
$env:TOKENIZERS_PARALLELISM = "true"
$env:HF_HUB_ENABLE_HF_TRANSFER = "1"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$Stage1Dir = Join-Path $OutRoot "stage1"
$Stage2Dir = Join-Path $OutRoot "stage2"

if (-not (Test-Path (Join-Path $Stage1Dir "mix_meta.json"))) {
    Write-Host "=== [1/3] Building Stage 1 Pretraining Mix ($Stage1Tokens tokens, 32K 4-domain BPE) ===" -ForegroundColor Cyan
    & $Python -u -m deepkedi.scripts.prepare_datamix `
        --output-dir $Stage1Dir `
        --mix stage1_pretrain `
        --train-tokens $Stage1Tokens `
        --val-tokens-per-domain 300000 `
        --tokens-per-shard 200000000 `
        --vocab-size 32768 `
        --bpe-docs-per-domain 5000
} else {
    Write-Host "=== [1/3] Stage 1 already exists at $Stage1Dir (skipping) ===" -ForegroundColor Yellow
}

if (-not (Test-Path (Join-Path $Stage2Dir "mix_meta.json"))) {
    Write-Host "=== [2/3] Building Stage 2 Annealing Mix ($Stage2Tokens tokens, shared 32K tokenizer) ===" -ForegroundColor Cyan
    & $Python -u -m deepkedi.scripts.prepare_datamix `
        --output-dir $Stage2Dir `
        --mix stage2_anneal `
        --train-tokens $Stage2Tokens `
        --val-tokens-per-domain 300000 `
        --tokens-per-shard 200000000 `
        --tokenizer-dir (Join-Path $Stage1Dir "tokenizer")
} else {
    Write-Host "=== [2/3] Stage 2 already exists at $Stage2Dir (skipping) ===" -ForegroundColor Yellow
}

if (-not $SkipPush) {
    Write-Host "=== [3/3] Uploading $OutRoot -> private HF dataset repo $DataRepo ===" -ForegroundColor Cyan
    & $Python -u (Join-Path $PSScriptRoot "cloud.py") push-data $OutRoot --repo $DataRepo
}

Write-Host "All done! Launch H100 Secure training with ZERO idle tokenization time:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File .\launch_runpod_216m.ps1 -Stage stage1 -GpuProfile H100"
