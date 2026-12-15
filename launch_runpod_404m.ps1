# Launch DeepKedi-404M-A149M-MLA-MoE (375.7M total / 149.2M active, first_k_dense=2, 0 dead experts)
# on 25B tokens (21B Stage 1 + 4B Stage 2) using the cheapest $/token RunPod Secure Cloud GPUs.
#
# Auto-syncs checkpoints every 30 min to edededdy/deepkedi-runs and auto-resumes cleanly across
# 24h pod chunks (just re-run the exact same command if a pod hits --max-hours).
#
# Check live stock & prices anytime:
#   .\.venv\Scripts\python.exe cloud.py gpus
#
# Examples (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_404m.ps1 -Stage stage1 -GpuProfile Cheapest
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_404m.ps1 -Stage stage1 -GpuProfile PRO5000
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_404m.ps1 -Stage stage2 -GpuProfile Cheapest

param(
    [ValidateSet("stage1", "stage2", "stage3")]
    [string]$Stage = "stage1",
    [ValidateSet("Cheapest", "PRO5000", "L40S", "PRO4500", "A5000", "A40", "H100")]
    [string]$GpuProfile = "Cheapest",
    [ValidateSet("SECURE", "COMMUNITY")]
    [string]$Cloud = "SECURE",
    [string]$DataRepo = "edededdy/deepkedi-data-25b",
    [string]$RunsRepo = "edededdy/deepkedi-runs",
    [double]$MaxHours = 24.0,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$CloudPy = Join-Path $PSScriptRoot "cloud.py"

$S1Tokens = "21000000000"
$S2Tokens = "4000000000"
$ExtraTrainFlags = ""

switch ($GpuProfile) {
    "Cheapest" {
        # Ordered strictly by lowest total $/25B tokens on Secure Cloud (32GB-48GB VRAM -> no grad-ckpt!)
        $Gpus = @(
            "NVIDIA RTX PRO 5000 Blackwell",
            "NVIDIA L40S",
            "NVIDIA RTX PRO 4500 Blackwell",
            "NVIDIA A40"
        )
        $MB = "8"; $GA = "32"
    }
    "PRO5000" {
        $Gpus = @("NVIDIA RTX PRO 5000 Blackwell")
        $MB = "16"; $GA = "16"
    }
    "L40S" {
        $Gpus = @("NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation")
        $MB = "16"; $GA = "16"
    }
    "PRO4500" {
        $Gpus = @("NVIDIA RTX PRO 4500 Blackwell")
        $MB = "8"; $GA = "32"
    }
    "A5000" {
        # Cheapest $/hr ($0.27/hr Secure, 24GB VRAM -> needs grad-checkpointing)
        $Gpus = @("NVIDIA RTX A5000")
        $MB = "4"; $GA = "64"
        $ExtraTrainFlags = " --grad-checkpointing"
    }
    "A40" {
        $Gpus = @("NVIDIA A40")
        $MB = "16"; $GA = "16"
    }
    "H100" {
        $Gpus = @("NVIDIA H100 80GB HBM3", "NVIDIA H200")
        $MB = "32"; $GA = "8"
    }
}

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
        "--train-args", "--preset deepkedi-404m-a149m-mla-moe --stage pretrain --seq-len 2048 --micro-batch $MB --grad-accum $GA --max-tokens $S1Tokens --optimizer muon_adamw --lr 6e-4 --muon-lr 1.2e-3 --schedule cosine --dtype bf16 --compile$ExtraTrainFlags"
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
        "--max-hours", "6",
        "--command", $Cmd
    )
}

$ArgsList += @("--gpu") + $Gpus
if ($DryRun) {
    $ArgsList += "--dry-run"
}

& $Python @ArgsList
