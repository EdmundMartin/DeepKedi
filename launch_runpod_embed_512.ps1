# Launch Phase 1.5 High-Resolution (512x512) Adaptation of DeepKedi-Embed-Base-161M on RunPod.
#
# Initializes directly from the converged 256x256 checkpoint (edededdy/deepkedi-runs/deepkedi_embed_base_400k
# checkpoint_best) using dynamic axial 2D-RoPE at 512x512 (32x32 = 1,024 patches), streaming straight from
# the zero-unpack binary packs at hf://datasets/edededdy/deepkedi-data-25b/embed_highres_100k.
#
# Estimated cost on Secure A40 ($0.59/hr): ~2.2-2.8h (~$1.35-$1.65), comfortably within $2.50 cap!
#
# Usage:
#   # Preview exact RunPod payload (dry run):
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_embed_512.ps1 -DryRun
#
#   # Launch 2-epoch 512x512 adaptation with SigLIP-2-512 distillation (Option A):
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_embed_512.ps1 -GpuProfile A40 -BudgetUsd 2.50
#
#   # Launch 2-epoch pure SigLIP+MRL adaptation (Option B, zero teacher cache needed):
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_embed_512.ps1 -GpuProfile A40 -DistillWeight 0.0 -BudgetUsd 2.50

param(
    [ValidateSet("A40", "L40", "PRO4500", "PRO5000", "A5000", "Ada48")]
    [string]$GpuProfile = "A40",
    [ValidateSet("SECURE", "COMMUNITY")]
    [string]$Cloud = "SECURE",
    [string]$RunName = "deepkedi_embed_base_512_highres",
    [string]$RunsRepo = "edededdy/deepkedi-runs",
    [string]$InitRun = "deepkedi_embed_base_scale1m_v2",
    [string]$DataRepo = "edededdy/deepkedi-data-25b",
    [string]$DataSubdir = "embed_highres_100k",
    [int]$Epochs = 2,
    [double]$DistillWeight = 2.0,
    [double]$BudgetUsd = 3.00,
    [double]$MaxHours = 0.0,
    [switch]$AllowDirty,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$CloudPy = Join-Path $PSScriptRoot "cloud.py"

switch ($GpuProfile) {
    "A40" {
        $Gpus = @("NVIDIA A40")
        $RatePerHr = 0.59
        $BS = "128"; $Workers = "8"
    }
    "L40" {
        $Gpus = @("NVIDIA L40")
        $RatePerHr = 0.82
        $BS = "128"; $Workers = "8"
    }
    "PRO4500" {
        $Gpus = @("NVIDIA RTX PRO 4500 Blackwell")
        $RatePerHr = 0.72
        $BS = "96"; $Workers = "8"
    }
    "PRO5000" {
        $Gpus = @("NVIDIA RTX PRO 5000 Blackwell")
        $RatePerHr = 0.96
        $BS = "128"; $Workers = "8"
    }
    "A5000" {
        $Gpus = @("NVIDIA RTX A5000")
        $RatePerHr = 0.27
        $BS = "64"; $Workers = "6"
    }
    "Ada48" {
        $Gpus = @("NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation")
        $RatePerHr = 1.09
        $BS = "128"; $Workers = "8"
    }
}

if ($MaxHours -le 0.0) {
    $MaxHours = [math]::Max(0.5, [math]::Round(($BudgetUsd - 0.40) / $RatePerHr, 2))
}
Write-Host "Phase 1.5 (512x512) | Run=$RunName | Profile=$GpuProfile | Rate=`$$RatePerHr/hr ($Cloud) | Cap=${MaxHours}h (~`$$([math]::Round($MaxHours * $RatePerHr, 2)) max) | Epochs=$Epochs | BS=$BS | Distill=$DistillWeight" -ForegroundColor Cyan

$TrainArgs = "--preset base --image-size 512 --epochs $Epochs --micro-batch-size $BS --effective-batch-size $BS --no-grad-cache --grad-checkpointing --optimizer adamw --lr 1e-4 --warmup-steps 100 --distill-weight $DistillWeight --distill-temp 0.02 --distill-rel-weight 1.0 --distill-feat-weight 2.0 --dtype bf16 --num-workers $Workers --eval-interval 150 --eval-max-samples 1500 --save-interval 150 --log-interval 20"

$ArgsList = @(
    $CloudPy, "launch", $RunName,
    "--runs-repo", $RunsRepo,
    "--init-run", $InitRun,
    "--data-name", "embed_highres_100k",
    "--data-repo", $DataRepo,
    "--data-subdir", $DataSubdir,
    "--cloud", $Cloud,
    "--disk", "60",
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
