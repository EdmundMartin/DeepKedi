# Launch DeepKedi-216M-A98M-MLA-MoE (~12B tokens across General/Chat, Science, Code, Math) on RunPod
# Mirrors KediTherapist's cloud.py workflow: auto-syncs checkpoints + logs to HF, auto-resumes, self-terminates.
#
# Usage (from PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   .\launch_runpod_216m.ps1 -Stage stage1 -DryRun      # Preview RunPod JSON request first (free)
#   .\launch_runpod_216m.ps1 -Stage stage1              # Launch Stage 1 Pretraining (9.6B tokens)
#   .\launch_runpod_216m.ps1 -Stage stage2              # Launch Stage 2 Annealing (2.4B tokens) from Stage 1
#   .\launch_runpod_216m.ps1 -Stage stage3              # Launch Stage 3 SFT + GRPO RL + Q8_0 GGUF export

param(
    [ValidateSet("stage1", "stage2", "stage3")]
    [string]$Stage = "stage1",
    [ValidateSet("H100", "5090", "B200")]
    [string]$GpuProfile = "H100",
    [string]$RunsRepo = "edededdy/deepkedi-runs",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$CloudPy = Join-Path $PSScriptRoot "cloud.py"

switch ($GpuProfile) {
    "H100" {
        $Gpus = @("NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe")
        $S1Tokens = "9600000000";  $S2Tokens = "2400000000"
        $S1Hours  = "5.5";         $S2Hours  = "1.5";        $S3Hours = "1.5"
    }
    "5090" {
        $Gpus = @("NVIDIA GeForce RTX 5090")
        $S1Tokens = "11000000000"; $S2Tokens = "2800000000"
        $S1Hours  = "20.0";        $S2Hours  = "5.0";        $S3Hours = "4.0"
    }
    "B200" {
        $Gpus = @("NVIDIA B200")
        $S1Tokens = "8800000000";  $S2Tokens = "2200000000"
        $S1Hours  = "2.5";         $S2Hours  = "0.8";        $S3Hours = "0.8"
    }
}

if ($Stage -eq "stage1") {
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_216m_s1",
        "--build-mix", "stage1_pretrain",
        "--build-tokens", $S1Tokens,
        "--data-name", "mix_stage1",
        "--runs-repo", $RunsRepo,
        "--cloud", "COMMUNITY",
        "--disk", "100",
        "--sync-minutes", "30",
        "--max-hours", $S1Hours,
        "--train-args", "--preset deepkedi-216m-a98m-mla-moe --stage pretrain --seq-len 2048 --micro-batch 16 --grad-accum 16 --max-tokens $S1Tokens --optimizer muon_adamw --lr 8e-4 --muon-lr 1.5e-2 --schedule wsd --wsd-decay-frac 0.05 --dtype bf16 --compile"
    )
} elseif ($Stage -eq "stage2") {
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_216m_s2",
        "--init-run", "deepkedi_216m_s1",
        "--build-mix", "stage2_anneal",
        "--build-tokens", $S2Tokens,
        "--data-name", "mix_stage2",
        "--runs-repo", $RunsRepo,
        "--cloud", "COMMUNITY",
        "--disk", "100",
        "--sync-minutes", "20",
        "--max-hours", $S2Hours,
        "--train-args", "--preset deepkedi-216m-a98m-mla-moe --stage anneal --seq-len 2048 --micro-batch 16 --grad-accum 16 --max-tokens $S2Tokens --optimizer muon_adamw --lr 6e-4 --muon-lr 1.2e-2 --min-lr-ratio 0.02 --schedule wsd --dtype bf16 --compile"
    )
} else {
    $Cmd = "python3 -u -m deepkedi.scripts.train_runpod --preset deepkedi-216m-a98m-mla-moe --tokenizer-dir /workspace/init_synced/deepkedi_216m_s2/tokenizer --output-dir checkpoints/deepkedi_216m_s3 --init-from /workspace/init_synced/deepkedi_216m_s2/checkpoint_anneal_final --stage sft_rl --seq-len 2048 --micro-batch 8 --grad-accum 4 --lr 1.5e-4 --sft-smoltalk 25000 --sft-tulu3 15000 --sft-code 12000 --sft-tools 5000 --sft-epochs 2 --grpo-steps 80 --dtype bf16 && python3 -u -m deepkedi.scripts.export_gguf --checkpoint-dir checkpoints/deepkedi_216m_s3/grpo/checkpoint_grpo --tokenizer-dir /workspace/init_synced/deepkedi_216m_s2/tokenizer --output checkpoints/deepkedi_216m_s3/DeepKedi-216M-A98M-Q8_0.gguf --out-type q8_0"
    $ArgsList = @(
        $CloudPy, "launch", "deepkedi_216m_s3",
        "--init-run", "deepkedi_216m_s2",
        "--runs-repo", $RunsRepo,
        "--cloud", "COMMUNITY",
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
