# Launch DeepKedi-Embed-Base (161M total / 93M vision, d=768, MRL 128/256/512/768)
# on RunPod using the Milestone 2 (400K) 4-pillar mix + SigLIP-2 So400m distillation,
# reusing the existing DeepKedi private HF repos (edededdy/deepkedi-runs + deepkedi_404m_s1
# tokenizer & SVD text warm-start) under a strict dollar cap (default: $5.50 for $6 credit!).
#
# Estimated wall-clock & cost (build 400K mix + SigLIP-2 cache on-pod + 12 epochs + benchmarks):
#   Ada48   : L40S / RTX 6000 Ada ($1.09/hr, 48GB, bs=256 no ckpt) -> ~2.5-3.2h (~$2.80-$3.50) [RECOMMENDED]
#   PRO4500 : RTX PRO 4500 Blackwell ($0.72/hr, 32GB, bs=256)      -> ~3.0-4.0h (~$2.20-$2.90)
#   PRO5000 : RTX PRO 5000 Blackwell ($0.96/hr, 48GB, bs=256)      -> ~2.3-3.0h (~$2.20-$2.90)
#   A5000   : RTX A5000 ($0.27/hr, 24GB, bs=128 + ckpt)            -> ~6.5-8.5h (~$1.80-$2.30)
#
# Usage (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   # Preview exact RunPod payload (dry run):
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_embed_base.ps1 -DryRun
#
#   # Launch on Ada48 (L40S / RTX 6000 Ada) with strict $5.50 budget cap:
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_embed_base.ps1 -GpuProfile Ada48 -BudgetUsd 5.50
#
#   # Pull synced checkpoints & BENCHMARKS.md locally after completion:
#   .\.venv\Scripts\python.exe cloud.py pull deepkedi_embed_base_400k

param(
    [ValidateSet("Ada48", "PRO5000", "PRO4500", "L40", "A5000", "A40", "H100NVL", "H100")]
    [string]$GpuProfile = "Ada48",
    [ValidateSet("SECURE", "COMMUNITY")]
    [string]$Cloud = "SECURE",
    [string]$RunName = "deepkedi_embed_base_400k",
    [string]$RunsRepo = "edededdy/deepkedi-runs",
    [string]$InitRun = "deepkedi_404m_s1",
    [string]$DataRepo = "edededdy/deepkedi-data-25b",
    [string]$DataSubdir = "embed_4pillar_400k",
    [int]$Epochs = 12,
    [double]$BudgetUsd = 5.50,
    [double]$MaxHours = 0.0,
    [switch]$AllowDirty,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$CloudPy = Join-Path $PSScriptRoot "cloud.py"

$ExtraFlags = ""
switch ($GpuProfile) {
    "Ada48" {
        # Measured on L40S 44.4 GiB: bs=256 no-ckpt = 44.5 GiB (80MB OOM), bs=192 no-ckpt = ~34 GiB (10+ GiB headroom, 1x fwd!)
        $Gpus = @("NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation")
        $RatePerHr = 1.09
        $BS = "192"; $Workers = "8"
    }
    "PRO5000" {
        $Gpus = @("NVIDIA RTX PRO 5000 Blackwell")
        $RatePerHr = 0.96
        $BS = "192"; $Workers = "8"
    }
    "PRO4500" {
        $Gpus = @("NVIDIA RTX PRO 4500 Blackwell")
        $RatePerHr = 0.72
        $BS = "128"; $Workers = "8"
    }
    "L40" {
        $Gpus = @("NVIDIA L40")
        $RatePerHr = 0.82
        $BS = "192"; $Workers = "8"
    }
    "A5000" {
        $Gpus = @("NVIDIA RTX A5000")
        $RatePerHr = 0.27
        $BS = "128"; $Workers = "6"
        $ExtraFlags = " --grad-checkpointing"
    }
    "A40" {
        $Gpus = @("NVIDIA A40")
        $RatePerHr = 0.59
        $BS = "192"; $Workers = "8"
    }
    "H100NVL" {
        $Gpus = @("NVIDIA H100 NVL")
        $RatePerHr = 3.19
        $BS = "256"; $Workers = "8"
    }
    "H100" {
        $Gpus = @("NVIDIA H100 80GB HBM3", "NVIDIA H200")
        $RatePerHr = 4.39
        $BS = "256"; $Workers = "8"
    }
}

# Strict dollar budget cap (reserves $0.40 for boot + final HF sync + terminate)
if ($MaxHours -le 0.0) {
    $MaxHours = [math]::Max(0.5, [math]::Round(($BudgetUsd - 0.40) / $RatePerHr, 2))
}
Write-Host "Run=$RunName | Profile=$GpuProfile | Rate=`$$RatePerHr/hr ($Cloud) | Cap=${MaxHours}h (~`$$([math]::Round($MaxHours * $RatePerHr, 2)) max) | Epochs=$Epochs | BS=$BS" -ForegroundColor Cyan

$TrainArgs = "--preset base --epochs $Epochs --micro-batch-size $BS --effective-batch-size $BS --no-grad-cache --optimizer adamw --lr 8e-4 --warmup-steps 500 --distill-weight 2.0 --distill-temp 0.02 --distill-rel-weight 1.0 --distill-feat-weight 2.0 --dtype bf16 --num-workers $Workers --eval-interval 250 --eval-max-samples 1500 --save-interval 250 --log-interval 25$ExtraFlags"

$ArgsList = @(
    $CloudPy, "launch", $RunName,
    "--runs-repo", $RunsRepo,
    "--init-run", $InitRun,
    "--data-name", "embed_4pillar_400k",
    "--cloud", $Cloud,
    "--disk", "80",
    "--sync-minutes", "15",
    "--max-hours", "$MaxHours",
    "--train-args", $TrainArgs,
    "--command", "bash cloud/run_embed_pod.sh"
)

if ($DataRepo) {
    $ArgsList += @("--data-repo", $DataRepo)
    if ($DataSubdir) {
        $ArgsList += @("--data-subdir", $DataSubdir)
    }
}

$ArgsList += "--gpu"
$ArgsList += $Gpus

if ($AllowDirty) {
    $ArgsList += "--allow-dirty"
}
if ($DryRun) {
    $ArgsList += "--dry-run"
}

& $Python @ArgsList
