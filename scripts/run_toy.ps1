# 跑通 toy：冒烟测试 + 预训练 400 步 + 线性探测
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

& $py tests\test_smoke.py
& $py -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_toy.yaml --set train.steps_per_epoch=400
& $py -m snn_jepa.train.linear_probe --config configs/p1_jepa_toy.yaml
Write-Host "结果在 runs/p1_toy/"