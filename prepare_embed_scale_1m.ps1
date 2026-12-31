# Stage A Local Prep: Build the ~950K Binary-Packed Scale-Up Mix (861K fresh + 98K replay, max_side=384)
# + FREE local Radeon 890M SigLIP-2-SO400M-256 offline memmap teacher cache (resumable on Ctrl+C!)
# + optional direct upload to hf://datasets/edededdy/deepkedi-data-25b/embed_scale_1m (zero tarring!).
#
# Usage:
#   # Preview exact mix & sizes:
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_scale_1m.ps1 -Summary
#
#   # Build binary packs + local SigLIP-2-256 teacher cache (Ctrl+C safe & resumable!):
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_scale_1m.ps1
#
#   # Push completed packs + teacher cache to HF (zero unpack on RunPod!):
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_scale_1m.ps1 -Push

param(
    [string]$OutputDir = "data/embed_scale_1m",
    [int]$ImageMaxSide = 384,
    [int]$JpegQuality = 88,
    [int]$PackShardMb = 512,
    [string]$Teacher = "google/siglip2-so400m-patch16-256",
    [int]$TeacherBatchSize = 64,
    [string]$PushRepo = "edededdy/deepkedi-data-25b",
    [string]$PushSubdir = "embed_scale_1m",
    [switch]$SkipTeacherCache,
    [switch]$Push,
    [switch]$Summary
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$ArgsList = @(
    "-u", "-m", "deepkedi.scripts.prepare_embed_datamix",
    "--preset", "scale_1m",
    "--output-dir", $OutputDir,
    "--storage-format", "pack",
    "--image-max-side", "$ImageMaxSide",
    "--jpeg-quality", "$JpegQuality",
    "--pack-shard-mb", "$PackShardMb",
    "--teacher", $Teacher,
    "--teacher-batch-size", "$TeacherBatchSize",
    "--dtype", "bf16"
)

if ($Summary) { $ArgsList += "--summary" }
if ($SkipTeacherCache) { $ArgsList += "--skip-teacher-cache" }
if ($Push) { $ArgsList += @("--push-repo", $PushRepo, "--push-subdir", $PushSubdir) }

& $Python @ArgsList
