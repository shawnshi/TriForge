<#
.SYNOPSIS
  TriForge · Windows 11 + AMD Ryzen AI 9 H 365 (XDNA 2 NPU) FastFlowLM (Q4NX) 旁路环境核验与模型预拉取脚本。
  1. 检查 AMD NPU 驱动是否满足 >= 32.0.203.311
  2. 检查 / 指引静默安装 FastFlowLM (flm.exe)
  3. 预拉取可与 35B 主引擎同时驻留在 32GB 统一内存中的轻量 Q4NX 旁路模型 (默认 qwen3.5:4b 或 lfm3:1.7b)
#>
param(
    [string]$NpuModelTag = "qwen3.5:4b",
    [switch]$UseModelScope,
    [switch]$CheckOnly
)
$ErrorActionPreference = "Stop"

Write-Host "=== [1/3] 核验 Windows 11 AMD XDNA 2 NPU 驱动版本 (>= 32.0.203.311) ===" -ForegroundColor Cyan
$npuDrv = Get-CimInstance Win32_PnPSignedDriver -Filter "DeviceClass='COMPUTEACCELERATOR'" -ErrorAction SilentlyContinue |
    Where-Object { $_.Manufacturer -match 'AMD' -or $_.HardwareID -match 'VEN_1022' -or $_.DeviceName -match '\b(NPU|IPU)\b' } |
    Select-Object -First 1
if (-not $npuDrv) {
    $npuDrv = Get-CimInstance Win32_PnPSignedDriver -ErrorAction SilentlyContinue |
        Where-Object { ($_.DeviceName -match '\b(NPU|IPU)\b|XDNA|Ryzen AI') -and ($_.Manufacturer -match 'AMD' -or $_.HardwareID -match 'VEN_1022') } |
        Select-Object -First 1
}
if ($npuDrv) {
    Write-Host ("检出硬件: {0} ({1}) | 驱动版本: {2}" -f $npuDrv.DeviceName, $npuDrv.Manufacturer, $npuDrv.DriverVersion) -ForegroundColor Green
    if ([version]$npuDrv.DriverVersion -lt [version]"32.0.203.311") {
        Write-Host "[警告] 当前 NPU 驱动低于 FastFlowLM 最低要求 (32.0.203.311)，请通过 AMD Adrenalin / Ryzen AI 驱动包更新后再启用 NPU。" -ForegroundColor Yellow
    } else {
        Write-Host "[通过] 满足 FastFlowLM 最低驱动要求 (>= 32.0.203.311)" -ForegroundColor Green
    }
} else {
    Write-Host "[警告] 未检出已签名的 AMD NPU 驱动，请先安装 AMD Ryzen AI NPU 驱动 (>= 32.0.203.311)。" -ForegroundColor Yellow
}

Write-Host "=== [2/3] 检查 FastFlowLM (flm.exe) 运行时 ===" -ForegroundColor Cyan
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BundledFlm = Join-Path $RepoRoot "runtime\flm\flm.exe"
$flmPath = if (Test-Path $BundledFlm) { $BundledFlm } else { (Get-Command flm -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1) }
if (-not $flmPath) {
    $candidates = @(
        "C:\Program Files\flm\flm.exe",
        "C:\Program Files (x86)\flm\flm.exe",
        (Join-Path $env:ProgramFiles "FastFlowLM\flm.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\flm\flm.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\FastFlowLM\flm.exe")
    )
    $flmPath = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}
if (-not $flmPath) {
    Write-Host "未在 PATH 或默认目录中找到 flm.exe。请下载官方 flm-setup.msi 并执行: .\flm-setup.msi /qn" -ForegroundColor Yellow
    Write-Host "官方发布页: https://github.com/ROCm/FastFlowLM/releases" -ForegroundColor Gray
    exit 0
}
Write-Host "检出 flm: $flmPath" -ForegroundColor Green

if ($CheckOnly) {
    Write-Host "`n[CheckOnly] 环境核验完成，跳过模型拉取。" -ForegroundColor Cyan
    exit 0
}

Write-Host "=== [3/3] 预拉取 32GB 共存安全区 Q4NX 旁路模型 ($NpuModelTag) ===" -ForegroundColor Cyan
$pullArgs = @("pull", $NpuModelTag)
if ($UseModelScope) { $pullArgs += "--modelscope" }
& $flmPath @pullArgs

Write-Host "`nNPU 旁路准备完毕。现在可通过 TriForge 一键启动后台服务与可视化管理控制台:" -ForegroundColor Green
Write-Host "  .\target\release\triforge.exe server start --port 8000 --ui" -ForegroundColor Cyan
Write-Host "启动后可在 Web 控制台顶部点击『加载 NPU』，或通过 CLI 加载:" -ForegroundColor Green
Write-Host "  .\target\release\triforge.exe model load qwen3.5-4b-npu  # 或 triforge npu load" -ForegroundColor Cyan
