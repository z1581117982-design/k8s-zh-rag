# One-click launcher for the RAG self-test CLI.
#
# Usage (PowerShell):
#   .\start.ps1                      interactive mode
#   .\start.ps1 "Pod eviction conditions"   single question
#   .\start.ps1 --no-llm             retrieval only, no API cost
#
# If blocked by execution policy:
#   powershell -ExecutionPolicy Bypass -File .\start.ps1
#
# NOTE: keep this file ASCII-only. Windows PowerShell 5.1 reads .ps1 as ANSI
# and will fail to parse non-ASCII literals without a BOM.

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

# Both dependency dirs must be on the path:
#   chromadb lives in pylibs_chroma, rank_bm25 lives in pylibs.
$env:PYTHONPATH = "$PWD\pylibs;$PWD\pylibs_chroma"

# Keep the model cache inside the repo instead of the user profile.
$env:HF_HOME = "$PWD\.cache\hf"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:PYTHONIOENCODING = 'utf-8'
chcp 65001 > $null

Write-Host "[start] loading (first run reads bge-m3, 10-40s)..." -ForegroundColor DarkGray
python src\ask.py @args
