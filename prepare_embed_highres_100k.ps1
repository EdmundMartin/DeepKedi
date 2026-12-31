# Build the Phase 1.5 High-Res (1024px) Binary-Packed Dataset (~99K unique -> ~108.6K effective)
# directly into ~12-16 zero-unpack .bin shards (zero loose JPEGs on NTFS or RunPod!),
# optionally precompute google/siglip2-so400m-patch16-512 offline memmap embeddings,
# and optionally push straight to hf://datasets/edededdy/deepkedi-data-25b/embed_highres_100k.
#
# Usage:
#   # Preview exact mix & sizes:
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_highres_100k.ps1 -Summary
#
#   # Build binary packs + SigLIP-2-512 teacher cache locally (resumable on Ctrl+C!):
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_highres_100k.ps1
#
#   # Build binary packs ONLY (Option B: pure SigLIP+MRL fine-tune, zero teacher caching) & push to HF:
#   powershell -ExecutionPolicy Bypass -File .\prepare_embed_highres_100k.ps1 -SkipTeacherCache -Push

param(
    [string]$OutputDir = "data/embed_highres_100k",
    [int]$ImageMaxSide = 1024,
    [int]$JpegQuality = 88,
    [int]$PackShardMb = 512,
    [string]$Teacher = "google/siglip2-so400m-patch16-512",
    [int]$TeacherBatchSize = 32,
    [string]$PushRepo = "edededdy/deepkedi-data-25b",
    [string]$PushSubdir = "embed_highres_100k",
    [switch]$SkipTeacherCache,
    [switch]$Push,
    [switch]$Summary
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$ArgsList = @(
    "-u", "-m", "deepkedi.scripts.prepare_embed_datamix",
    "--preset", "highres_100k",
    "--output-dir", $OutputDir,
    "--storage-format", "pack",
    "--image-max-side", "$ImageMaxSide",
    "--jpeg-quality", "$JpegQuality",
    "--pack-shard-mb", "$PackShardMb",
    "--teacher", $Teacher,
    "--teacher-batch-size", "$TeacherBatchSize",
    "--dtype", "bf16"
)

if ($Summary) {
    $ArgsList += "--summary"
}
if ($SkipTeacherCache) {
    $ArgsList += "--skip-teacher-cache"
}
if ($Push) {
    $ArgsList += @("--push-repo", $PushRepo, "--push-subdir", $PushSubdir)
}

& $Python @ArgsList
