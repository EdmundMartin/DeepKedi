# Launch Stage A Scale-Up Continuation of DeepKedi-Embed-Base-161M on RunPod (~950K pairs @ 256x256).
#
# Initializes directly from deepkedi_embed_base_400k/checkpoint_best (preserving calibrated logit_scale
# & logit_bias) and trains 3-4 epochs over 959.6K pairs (861K brand-new unseen images + 98K replay)
# straight from zero-unpack .bin packs + precomputed SigLIP-2-256 memmap cache.
#
# Estimated wall-clock & cost on Secure A40 ($0.59/hr, bs=192 no-ckpt, ~115 pairs/s):
#   3 epochs (~2.88M pairs, 14,993 steps): ~7.0h (~$4.15)
#   4 epochs (~3.84M pairs, 19,990 steps): ~9.3h (~$5.50)
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_embed_scale_1m.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_embed_scale_1m.ps1 -GpuProfile A40 -Epochs 4 -BudgetUsd 6.50

param(
    [ValidateSet("A40", "L40", "PRO5000", "PRO4500", "Ada48")]
    [string]$GpuProfile = "A40",
    [ValidateSet("SECURE", "COMMUNITY")]
    [string]$Cloud = "SECURE",
    [string]$RunName = "deepkedi_embed_base_scale1m_v2",
    [string]$RunsRepo = "edededdy/deepkedi-runs",
    [string]$InitRun = "deepkedi_embed_base_400k",
    [string]$DataRepo = "edededdy/deepkedi-data-25b",
    [string]$DataSubdir = "embed_scale_1m",
    [int]$Epochs = 4,
    [double]$BudgetUsd = 7.50,
    [double]$MaxHours = 0.0,
    [switch]$AllowDirty,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$CloudPy = Join-Path $PSScriptRoot "cloud.py"

switch ($GpuProfile) {
    "A40"     { $Gpus = @("NVIDIA A40"); $RatePerHr = 0.59; $BS = "192"; $Workers = "8" }
    "L40"     { $Gpus = @("NVIDIA L40"); $RatePerHr = 0.82; $BS = "192"; $Workers = "8" }
    "PRO5000" { $Gpus = @("NVIDIA RTX PRO 5000 Blackwell"); $RatePerHr = 0.96; $BS = "192"; $Workers = "8" }
    "PRO4500" { $Gpus = @("NVIDIA RTX PRO 4500 Blackwell"); $RatePerHr = 0.72; $BS = "128"; $Workers = "8" }
    "Ada48"   { $Gpus = @("NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation"); $RatePerHr = 1.09; $BS = "192"; $Workers = "8" }
}

if ($MaxHours -le 0.0) {
    $MaxHours = [math]::Max(0.5, [math]::Round(($BudgetUsd - 0.40) / $RatePerHr, 2))
}
Write-Host "Stage A (scale_1m @ 256) | Run=$RunName | Profile=$GpuProfile | Rate=`$$RatePerHr/hr ($Cloud) | Cap=${MaxHours}h (~`$$([math]::Round($MaxHours * $RatePerHr, 2)) max) | Epochs=$Epochs | BS=$BS" -ForegroundColor Cyan

$TrainArgs = "--preset base --epochs $Epochs --micro-batch-size $BS --effective-batch-size $BS --no-grad-cache --optimizer adamw --lr 2.5e-4 --warmup-steps 500 --distill-weight 2.0 --distill-temp 0.02 --distill-rel-weight 1.0 --distill-feat-weight 2.0 --dtype bf16 --num-workers $Workers --eval-interval 500 --eval-max-samples 1500 --save-interval 500 --log-interval 50"

$ArgsList = @(
    $CloudPy, "launch", $RunName,
    "--runs-repo", $RunsRepo,
    "--init-run", $InitRun,
    "--data-name", "embed_scale_1m",
    "--data-repo", $DataRepo,
    "--data-subdir", $DataSubdir,
    "--cloud", $Cloud,
    "--disk", "90",
    "--sync-minutes", "15",
    "--max-hours", "$MaxHours",
    "--train-args", $TrainArgs,
    "--command", "bash cloud/run_embed_pod.sh"
)

$ArgsList += "--gpu"
$ArgsList += $Gpus

if ($AllowDirty) { $ArgsList += "--allow-dirty" }
if ($DryRun) { $ArgsList += "--dry-run" }

& $Python @ArgsList
