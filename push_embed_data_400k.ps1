# Pack local data/embed_4pillar_400k + SigLIP-2 cache into ~19 fast .tar/.npy files
# and push ONCE to your existing private HF dataset repo (edededdy/deepkedi-data-25b/embed_4pillar_400k).
#
# Resumable per file: safe to Ctrl+C and re-run anytime!
#
# Usage (PowerShell in C:\Users\edmar\Documents\DeepKedi):
#   powershell -ExecutionPolicy Bypass -File .\push_embed_data_400k.ps1

param(
    [string]$SourceDir = "data/embed_4pillar_400k",
    [string]$PackDir = "data/embed_4pillar_400k_pack",
    [string]$Repo = "edededdy/deepkedi-data-25b",
    [string]$Subdir = "embed_4pillar_400k",
    [switch]$PackOnly
)

$ErrorActionPreference = "Stop"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$ArgsList = @(
    "-u", "-m", "deepkedi.scripts.pack_and_push_embed_data",
    "--source-dir", $SourceDir,
    "--pack-dir", $PackDir,
    "--repo", $Repo,
    "--subdir", $Subdir
)
if ($PackOnly) {
    $ArgsList += "--pack-only"
}

& $Python @ArgsList
