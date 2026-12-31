# 跑精度–成本协议：T × u_th 敏感性（Deng 2020 Fig. 13 口径）
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$py = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

& $py tests\test_smoke.py
& $py -m snn_jepa.eval.protocol --config configs/eval_protocol.yaml
Write-Host "结果在 runs/p1_toy/protocol/protocol.csv"
