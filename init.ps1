$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "[init] Python"
python --version

Write-Host "[init] Static pipeline verification"
python .\verify_pipeline.py

Write-Host "[init] Dry-run first batch command plan"
python .\run_pipeline.py --dry-run --batch-id batch_0001

