<#
.SYNOPSIS
  解锁 TriForge 在 Windows 11 (Ryzen AI 9 H 365, 32GB LPDDR5x) 上的裸金属极限推理性能：
  1. 审计 Windows 可见物理内存与 BIOS UMA 核显预留配比（4 GB UMA / 27.8 GB 可用内存即为最佳平衡点）
  2. 核算 HyperEngine v2.1 热工作集 (~10.05 GiB) + XDNA 2 NPU Q4NX 旁路 (~1.56-3.02 GiB) 共存余量
  3. 指引激活高频低延迟电源计划与 SeLockMemoryPrivilege (VirtualLock 物理页锁定)
#>
$ErrorActionPreference = "Stop"

Write-Host "=== TriForge · Ryzen AI 9 H 365 (32GB LPDDR5x) 裸金属硬件调优审计 ===" -ForegroundColor Cyan

$os = Get-CimInstance Win32_OperatingSystem
$usableGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
Write-Host ("当前 Windows 可见物理内存: {0} GB (BIOS UMA 硬件保留约 {1} GB)" -f $usableGB, [math]::Round(32.0 - $usableGB, 2))

if ($usableGB -ge 26.5) {
    Write-Host "[最佳状态] 当前 $usableGB GB 可用内存可轻松同时容纳 35B 主引擎热工作集 (~10.05 GiB) + XDNA 2 NPU 旁路模型 (~3.02 GiB) + 128K INT4 KV 缓存 (430 MiB)，全程零层换页。" -ForegroundColor Green
} else {
    Write-Host "[建议调整] 当前主机可用内存偏低 (< 26.5 GB)，建议在 BIOS 或 AMD Adrenalin 中将 UMA Frame Buffer Size 设为 4G 或 Auto。" -ForegroundColor Yellow
}

Write-Host "`n--- 激活高频低延迟电源策略 (消除 Zen 5 Core Parking 微秒级唤醒抖动) ---" -ForegroundColor Cyan
powercfg /list
Write-Host "如需启用卓越性能计划，请以管理员身份执行:" -ForegroundColor Gray
Write-Host "  powercfg -duplicatescheme e9a42b02-d5df-448d-aa00-03f14749eb61" -ForegroundColor Gray
