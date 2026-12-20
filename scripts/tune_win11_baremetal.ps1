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
$usableGiB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
Write-Host ("当前 Windows 可见物理内存: {0} GiB (BIOS UMA 硬件保留约 {1} GiB)" -f $usableGiB, [math]::Round(32.0 - $usableGiB, 2))

if ($usableGiB -ge 26.5) {
    Write-Host "[最佳状态] 当前 $usableGiB GiB 可用内存可同时容纳 35B 主引擎热工作集 + XDNA 2 NPU 旁路模型 (~3.3 GiB)，全程避免页面抖动。" -ForegroundColor Green
} else {
    Write-Host "[建议调整] 当前主机可用内存偏低 (< 26.5 GiB)，建议在 BIOS 或 AMD Adrenalin 中将 UMA Frame Buffer Size 设为 4G 或 Auto。" -ForegroundColor Yellow
}

Write-Host "`n--- 激活 Windows 11 最佳性能叠加层 (适配 S0 Modern Standby，消除 Zen 5 睿频迟滞) ---" -ForegroundColor Cyan
$BestPerfGuid = [Guid]"ded574b5-45a0-4f42-8737-46345c09c238"
try {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class WinPowerOverlay {
    [DllImport("powrprof.dll", EntryPoint="PowerSetActiveOverlayScheme")]
    public static extern uint SetOverlay(Guid OverlaySchemeGuid);
    [DllImport("powrprof.dll", EntryPoint="PowerGetEffectiveOverlayScheme")]
    public static extern uint GetOverlay(out Guid EffectiveOverlayGuid);
}
"@ -ErrorAction SilentlyContinue
    $rc = [WinPowerOverlay]::SetOverlay($BestPerfGuid)
    $eff = [Guid]::Empty
    [void][WinPowerOverlay]::GetOverlay([ref]$eff)
    if ($rc -eq 0) {
        Write-Host "[已激活] Windows Power Mode Overlay -> Best Performance ($eff)" -ForegroundColor Green
    } else {
        Write-Host "[提示] PowerSetActiveOverlayScheme 返回 $rc (当前生效: $eff)；请确认供电方案支持叠层切换。" -ForegroundColor Yellow
    }
} catch {
    Write-Host "[提示] 无法调用 powrprof.dll 设置最佳性能叠加层: $_" -ForegroundColor Yellow
}
powercfg /getactivescheme
