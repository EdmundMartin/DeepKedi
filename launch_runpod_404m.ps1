# Launch DeepKedi-404M-A149M-MLA-MoE (375.7M total / 149.2M active, first_k_dense=2, 0 dead experts)
# on 25B tokens (21B Stage 1 + 4B Stage 2) with a strict per-run dollar budget (default: $20.00).
#
# Uses WSD schedule in Stage 1 so you can pause right at $20 (~6.0-6.8B tokens), inspect the
# validation curve, and EITHER resume seamlessly to 21B OR jump straight into Stage 2 annealing!
#
# Live Secure Cloud ranking by tokens per $20:
#   Ada48    : L40S / RTX 6000 Ada ($1.09/hr, 48GB) -> ~18.0h = ~6.3-6.8B tok for $20  [RECOMMENDED]
#   PRO4500  : RTX PRO 4500 Blackwell ($0.72/hr, 32GB) -> ~27.3h = ~6.0-6.4B tok for $20
#   PRO5000  : RTX PRO 5000 Blackwell ($0.96/hr, 48GB) -> ~20.5h = ~7.2-8.0B tok for $20 (if in stock)
#   A5000    : RTX A5000 ($0.27/hr, 24GB + grad-ckpt) -> ~72.0h = ~5.8B tok for $20
#   L40      : L40 ($0.82/hr, 48GB) -> ~24.0h = ~5.0-5.5B tok for $20
#   A40      : A40 ($0.59/hr, 48GB) -> ~33.3h = ~4.5B tok for $20
#   H100NVL  : H100 NVL ($3.19/hr, 94GB) -> ~6.1h = ~3.6B tok for $20
#
# Usage (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_404m.ps1 -Stage stage1 -GpuProfile Ada48 -BudgetUsd 20
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_404m.ps1 -Stage stage1 -GpuProfile PRO4500 -BudgetUsd 20

param(
    [ValidateSet("stage1", "stage2", "stage3")]
    [string]$Stage = "stage1",
    [ValidateSet("Ada48", "PRO5000", "PRO4500", "L40", "A5000", "A40", "H100NVL", "H100")]
    [string]$GpuProfile = "Ada48",
    [ValidateSet("SECURE", "COMMUNITY")]
    [string]$Cloud = "SECURE",
    [string]$DataRepo = "edededdy/deepkedi-data-25b",
    [string]$RunsRepo = "edededdy/deepkedi-runs",
    [double]$BudgetUsd = 20.0,
    [double]$MaxHours = 0.0,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$CloudPy = Join-Path $PSScriptRoot "cloud.py"

$S1Tokens = "21000000000"
$S2Tokens = "4000000000"
$ExtraTrainFlags = ""

switch ($GpuProfile) {
    "Ada48" {
        # Both L40S and RTX 6000 Ada are 48GB AD102 (362 TFLOPS BF16) at $1.09/hr Secure
        # MB=8 GA=32 keeps peak VRAM ~23 GiB (44.4 GiB usable -> zero eval OOM, no grad-ckpt!)
        $Gpus = @("NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation")
        $RatePerHr = 1.09
        $MB = "8"; $GA = "32"
    }
    "PRO5000" {
        $Gpus = @("NVIDIA RTX PRO 5000 Blackwell")
        $RatePerHr = 0.96
        $MB = "8"; $GA = "32"
    }
    "PRO4500" {
        $Gpus = @("NVIDIA RTX PRO 4500 Blackwell")
        $RatePerHr = 0.72
        $MB = "8"; $GA = "32"
    }
    "L40" {
        $Gpus = @("NVIDIA L40")
        $RatePerHr = 0.82
        $MB = "8"; $GA = "32"
    }
    "A5000" {
        $Gpus = @("NVIDIA RTX A5000")
        $RatePerHr = 0.27
        $MB = "4"; $GA = "64"
        $ExtraTrainFlags = " --grad-checkpointing"
    }
    "A40" {
        $Gpus = @("NVIDIA A40")
        $RatePerHr = 0.59
        $MB = "8"; $GA = "32"
    }
    "H100NVL" {
        $Gpus = @("NVIDIA H100 NVL")
        $RatePerHr = 3.19
        $MB = "32"; $GA = "8"
    }
    "H100" {
        $Gpus = @("NVIDIA H100 80GB HBM3", "NVIDIA H200")
        $RatePerHr = 4.39
        $MB = "32"; $GA = "8"
    }
}

# Enforce strict dollar budget (reserve $0.35 for boot + final HF checkpoint sync)
if ($MaxHours -le 0.0) {
    $MaxHours = [math]::Max(0.5, [math]::Round(($BudgetUsd - 0.35) / $RatePerHr, 2))
}
Write-Host "Profile=$GpuProfile | Rate=`$$RatePerHr/hr ($Cloud) | Cap=${MaxHours}h (~`$$([math]::Round($MaxHours * $RatePerHr, 2)) max)" -ForegroundColor Cyan

if ($Stage -eq "stage1") {
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_404m_s1",
        "--data-name", "deepkedi_mix25b",
        "--data-repo", $DataRepo,
        "--data-subdir", "stage1",
        "--runs-repo", $RunsRepo,
        "--cloud", $Cloud,
        "--disk", "120",
        "--sync-minutes", "30",
        "--max-hours", "$MaxHours",
        "--train-args", "--preset deepkedi-404m-a149m-mla-moe --stage pretrain --seq-len 2048 --micro-batch $MB --grad-accum $GA --max-tokens $S1Tokens --optimizer muon_adamw --lr 6e-4 --muon-lr 1.2e-3 --schedule wsd --wsd-decay-frac 0.05 --dtype bf16 --compile$ExtraTrainFlags"
    )
} elseif ($Stage -eq "stage2") {
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_404m_s2",
        "--init-run", "deepkedi_404m_s1",
        "--data-name", "deepkedi_mix25b",
        "--data-repo", $DataRepo,
        "--data-subdir", "stage2",
        "--runs-repo", $RunsRepo,
        "--cloud", $Cloud,
        "--disk", "100",
        "--sync-minutes", "20",
        "--max-hours", "$MaxHours",
        "--train-args", "--preset deepkedi-404m-a149m-mla-moe --stage anneal --seq-len 2048 --micro-batch $MB --grad-accum $GA --max-tokens $S2Tokens --optimizer muon_adamw --lr 2.5e-4 --muon-lr 5.0e-4 --min-lr-ratio 0.02 --schedule wsd --dtype bf16 --compile$ExtraTrainFlags"
    )
} else {
    $Cmd = "python3 -u -m deepkedi.scripts.train_runpod --preset deepkedi-404m-a149m-mla-moe --tokenizer-dir /workspace/init_synced/deepkedi_404m_s2/tokenizer --output-dir checkpoints/deepkedi_404m_s3 --init-from /workspace/init_synced/deepkedi_404m_s2/checkpoint_anneal_final --stage sft_rl --seq-len 2048 --micro-batch 4 --grad-accum 8 --lr 1.2e-4 --sft-smoltalk 25000 --sft-tulu3 15000 --sft-code 12000 --sft-tools 5000 --sft-epochs 2 --grpo-steps 80 --dtype bf16 && python3 -u -m deepkedi.scripts.export_gguf --checkpoint-dir checkpoints/deepkedi_404m_s3/grpo/checkpoint_grpo --tokenizer-dir /workspace/init_synced/deepkedi_404m_s2/tokenizer --output checkpoints/deepkedi_404m_s3/DeepKedi-404M-A149M-Q8_0.gguf --out-type q8_0"
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_404m_s3",
        "--init-run", "deepkedi_404m_s2",
        "--runs-repo", $RunsRepo,
        "--cloud", $Cloud,
        "--disk", "80",
        "--sync-minutes", "15",
        "--max-hours", "$MaxHours",
        "--command", $Cmd
    )
}

$ArgsList += @("--gpu") + $Gpus
if ($DryRun) {
    $ArgsList += "--dry-run"
}

& $Python @ArgsList
