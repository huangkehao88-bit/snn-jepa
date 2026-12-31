# 建虚拟环境并装依赖（CPU 版 torch，够跑 toy）
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install torch numpy pyyaml
Write-Host "环境就绪：.\.venv\Scripts\python.exe"