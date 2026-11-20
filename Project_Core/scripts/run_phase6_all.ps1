# Phase 6 unattended compute sequence. Safe to restart: every step reuses only exact completed artifacts.
#   powershell -ExecutionPolicy Bypass -File Project_Core\scripts\run_phase6_all.ps1
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$env:PYTHONPATH = "Project_Core\src"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$py = ".\.venv\Scripts\python.exe"
$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
New-Item -ItemType Directory -Force "Logs\phase06" | Out-Null
& $py -X utf8 -u Project_Core\scripts\run_phase6_plan.py --plan Project_Core\configs\phase6_main.json *> "Logs\phase06\${stamp}_grid.log"
& $py -X utf8 -u Project_Core\scripts\phase6_retrain.py *> "Logs\phase06\${stamp}_retrain.log"
& $py -X utf8 Project_Core\scripts\verify_phase6.py *> "Logs\phase06\${stamp}_verify.log"
& $py -X utf8 Project_Core\scripts\select_phase6.py *> "Logs\phase06\${stamp}_select_report.log"
"done" | Out-File "Logs\phase06\${stamp}_ALL_DONE.txt"
