# Launch DeepKedi-216M-A98M-MLA-MoE (~12B tokens across General/Chat, Science, Code, Math) on RunPod
# Mirrors KediTherapist's cloud.py workflow: auto-syncs checkpoints + logs to HF, auto-resumes, self-terminates.
#
# Check live stock & prices anytime:
#   .\.venv\Scripts\python.exe cloud.py gpus
#
# Examples (from PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_216m.ps1 -Stage stage1 -GpuProfile 5090 -Cloud COMMUNITY
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_216m.ps1 -Stage stage1 -GpuProfile PRO6000 -Cloud COMMUNITY
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_216m.ps1 -Stage stage1 -GpuProfile H100 -Cloud SECURE
#   powershell -ExecutionPolicy Bypass -File .\launch_runpod_216m.ps1 -Stage stage1 -GpuProfile 4090 -Cloud COMMUNITY

param(
    [ValidateSet("stage1", "stage2", "stage3")]
    [string]$Stage = "stage1",
    [ValidateSet("H100", "A40", "L40S", "5090", "4090", "H200", "PRO6000", "B200")]
    [string]$GpuProfile = "H100",
    [ValidateSet("SECURE", "COMMUNITY")]
    [string]$Cloud = "SECURE",
    [string]$DataRepo = "edededdy/deepkedi-data-mix4",
    [string]$RunsRepo = "edededdy/deepkedi-runs",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$CloudPy = Join-Path $PSScriptRoot "cloud.py"

$ExtraTrainFlags = ""
switch ($GpuProfile) {
    "H100" {
        $Gpus = @("NVIDIA H100 80GB HBM3", "NVIDIA H200")
        $S1Tokens = $(if ($Cloud -eq "SECURE") { "5800000000" } else { "9600000000" })
        $S2Tokens = $(if ($Cloud -eq "SECURE") { "1500000000" } else { "2400000000" })
        $S1Hours  = $(if ($Cloud -eq "SECURE") { "3.2" } else { "5.5" })
        $S2Hours  = $(if ($Cloud -eq "SECURE") { "1.8" } else { "2.8" })
        $S3Hours  = $(if ($Cloud -eq "SECURE") { "0.8" } else { "1.1" })
        $MB = "32"; $GA = "8"
    }
    "A40" {
        $Gpus = @("NVIDIA A40")
        $S1Tokens = "5800000000"
        $S2Tokens = "1500000000"
        $S1Hours  = "24.0"
        $S2Hours  = "8.5"
        $S3Hours  = "3.0"
        $MB = "16"; $GA = "16"
    }
    "L40S" {
        $Gpus = @("NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA A40")
        $S1Tokens = "5800000000"
        $S2Tokens = "1500000000"
        $S1Hours  = "14.0"
        $S2Hours  = "6.0"
        $S3Hours  = "2.0"
        $MB = "16"; $GA = "16"
    }
    "5090" {
        $Gpus = @("NVIDIA GeForce RTX 5090")
        $S1Tokens = $(if ($Cloud -eq "SECURE") { "5400000000" } else { "11000000000" })
        $S2Tokens = $(if ($Cloud -eq "SECURE") { "1400000000" } else { "2800000000" })
        $S1Hours  = $(if ($Cloud -eq "SECURE") { "9.8" } else { "20.0" })
        $S2Hours  = $(if ($Cloud -eq "SECURE") { "2.6" } else { "5.0" })
        $S3Hours  = $(if ($Cloud -eq "SECURE") { "2.2" } else { "4.0" })
        $MB = "8"; $GA = "32"
    }
    "4090" {
        $Gpus = @("NVIDIA GeForce RTX 4090")
        $S1Tokens = $(if ($Cloud -eq "SECURE") { "5600000000" } else { "12000000000" })
        $S2Tokens = $(if ($Cloud -eq "SECURE") { "1400000000" } else { "3000000000" })
        $S1Hours  = $(if ($Cloud -eq "SECURE") { "15.5" } else { "36.0" })
        $S2Hours  = $(if ($Cloud -eq "SECURE") { "4.0" } else { "9.0" })
        $S3Hours  = $(if ($Cloud -eq "SECURE") { "3.4" } else { "4.0" })
        $MB = "8"; $GA = "32"
        $ExtraTrainFlags = " --grad-checkpointing"
    }
    "H200" {
        $Gpus = @("NVIDIA H200", "NVIDIA H100 80GB HBM3")
        $S1Tokens = $(if ($Cloud -eq "SECURE") { "5100000000" } else { "9600000000" })
        $S2Tokens = $(if ($Cloud -eq "SECURE") { "1300000000" } else { "2400000000" })
        $S1Hours  = $(if ($Cloud -eq "SECURE") { "2.6" } else { "4.0" })
        $S2Hours  = $(if ($Cloud -eq "SECURE") { "0.7" } else { "1.1" })
        $S3Hours  = "0.7"
        $MB = "16"; $GA = "16"
    }
    "PRO6000" {
        $Gpus = @("NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
        $S1Tokens = $(if ($Cloud -eq "SECURE") { "4000000000" } else { "9600000000" })
        $S2Tokens = $(if ($Cloud -eq "SECURE") { "1000000000" } else { "2400000000" })
        $S1Hours  = $(if ($Cloud -eq "SECURE") { "5.0" } else { "8.0" })
        $S2Hours  = $(if ($Cloud -eq "SECURE") { "1.4" } else { "2.0" })
        $S3Hours  = "1.2"
        $MB = "16"; $GA = "16"
    }
    "B200" {
        $Gpus = @("NVIDIA B200", "NVIDIA B300 SXM6 AC")
        $S1Tokens = $(if ($Cloud -eq "SECURE") { "5800000000" } else { "8800000000" })
        $S2Tokens = $(if ($Cloud -eq "SECURE") { "1500000000" } else { "2200000000" })
        $S1Hours  = $(if ($Cloud -eq "SECURE") { "1.6" } else { "2.5" })
        $S2Hours  = $(if ($Cloud -eq "SECURE") { "0.45" } else { "0.8" })
        $S3Hours  = "0.5"
        $MB = "16"; $GA = "16"
    }
}

if ($Stage -eq "stage1") {
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_216m_s1",
        "--data-name", "deepkedi_mix4",
        "--runs-repo", $RunsRepo,
        "--cloud", $Cloud,
        "--disk", "100",
        "--sync-minutes", "30",
        "--max-hours", $S1Hours,
        "--train-args", "--preset deepkedi-216m-a98m-mla-moe --stage pretrain --seq-len 2048 --micro-batch $MB --grad-accum $GA --max-tokens $S1Tokens --optimizer muon_adamw --lr 8e-4 --muon-lr 1.5e-3 --schedule cosine --dtype bf16 --compile$ExtraTrainFlags"
    )
    if ($DataRepo) {
        $ArgsList += @("--data-repo", $DataRepo, "--data-subdir", "stage1")
    } else {
        $ArgsList += @("--build-mix", "stage1_pretrain", "--build-tokens", $S1Tokens)
    }
} elseif ($Stage -eq "stage2") {
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_216m_s2",
        "--init-run", "deepkedi_216m_s1",
        "--data-name", "deepkedi_mix4",
        "--runs-repo", $RunsRepo,
        "--cloud", $Cloud,
        "--disk", "100",
        "--sync-minutes", "20",
        "--max-hours", $S2Hours,
        "--train-args", "--preset deepkedi-216m-a98m-mla-moe --stage anneal --seq-len 2048 --micro-batch $MB --grad-accum $GA --max-tokens $S2Tokens --optimizer muon_adamw --lr 3e-4 --muon-lr 6e-4 --min-lr-ratio 0.02 --schedule wsd --dtype bf16 --compile$ExtraTrainFlags"
    )
    if ($DataRepo) {
        $ArgsList += @("--data-repo", $DataRepo, "--data-subdir", "stage2")
    } else {
        $ArgsList += @("--build-mix", "stage2_anneal", "--build-tokens", $S2Tokens)
    }
} else {
    $Cmd = "python3 -u -m deepkedi.scripts.train_runpod --preset deepkedi-216m-a98m-mla-moe --tokenizer-dir /workspace/init_synced/deepkedi_216m_s2/tokenizer --output-dir checkpoints/deepkedi_216m_s3 --init-from /workspace/init_synced/deepkedi_216m_s2/checkpoint_anneal_final --stage sft_rl --seq-len 2048 --micro-batch 8 --grad-accum 4 --lr 1.5e-4 --sft-smoltalk 25000 --sft-tulu3 15000 --sft-code 12000 --sft-tools 5000 --sft-epochs 2 --grpo-steps 80 --dtype bf16 && python3 -u -m deepkedi.scripts.export_gguf --checkpoint-dir checkpoints/deepkedi_216m_s3/grpo/checkpoint_grpo --tokenizer-dir /workspace/init_synced/deepkedi_216m_s2/tokenizer --output checkpoints/deepkedi_216m_s3/DeepKedi-216M-A98M-Q8_0.gguf --out-type q8_0"
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_216m_s3",
        "--init-run", "deepkedi_216m_s2",
        "--runs-repo", $RunsRepo,
        "--cloud", $Cloud,
        "--disk", "80",
        "--sync-minutes", "15",
        "--max-hours", $S3Hours,
        "--command", $Cmd
    )
}

$ArgsList += @("--gpu") + $Gpus
if ($DryRun) {
    $ArgsList += "--dry-run"
}

& $Python @ArgsList
