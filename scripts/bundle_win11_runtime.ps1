<#
.SYNOPSIS
  将 TriForge 运行所需依赖整合至项目 `runtime/` 目录，降低跨机零安装部署难度。
  1. `runtime\rocm\`: 预编译 `gfx1150_qwen4.hsaco` (24 KB) + 自包含运行时 `amdhip64_7.dll` (16.7 MB)
     （注：4.05 GB 的 `hipcc` 为离线编译器，运行期无需分发；仅需 `.hsaco` + `amdhip64_7.dll` 即可驱动 Radeon 880M）
  2. `runtime\flm\`: 便携版 FastFlowLM (`flm.exe` + `*.dll` + `model_*.json` + `xclbins\` + 许可证声明，跳过 C++ SDK 头文件）
  可选 `-PackageDist`: 同时生成零安装便携发布包 `dist\TriForge-win64\`（含 `triforge.exe`、`runtime\` 与启动脚本）。
#>
param(
    [switch]$PackageDist,
    [switch]$SkipFlm,
    [switch]$SkipRocm
)
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RuntimeRoot = Join-Path $RepoRoot "runtime"
$RocmDst = Join-Path $RuntimeRoot "rocm"
$FlmDst = Join-Path $RuntimeRoot "flm"

New-Item -ItemType Directory -Force -Path $RuntimeRoot, $RocmDst, $FlmDst | Out-Null

function Find-HipccExe {
    $cmd = Get-Command hipcc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1
    if ($cmd) { return $cmd }
    if ($env:HIP_PATH) {
        $cand = Join-Path $env:HIP_PATH "bin\hipcc.exe"
        if (Test-Path $cand) { return $cand }
    }
    $found = Get-ChildItem "C:\Program Files\AMD\ROCm\*\bin\hipcc.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -ExpandProperty FullName -First 1
    return $found
}

if (-not $SkipRocm) {
    Write-Host "=== [1/2] 整合 Radeon 880M (gfx1150) GPU 运行时 -> runtime\rocm ===" -ForegroundColor Cyan
    $HipSrc = Join-Path $RepoRoot "kernels\gfx1150_qwen4.hip"
    $HsacoKernels = Join-Path $RepoRoot "kernels\gfx1150_qwen4.hsaco"
    $Hipcc = Find-HipccExe
    if ($Hipcc -and ((-not (Test-Path $HsacoKernels)) -or ((Get-Item $HipSrc).LastWriteTime -gt (Get-Item $HsacoKernels).LastWriteTime))) {
        Write-Host "检测到 hipcc: $Hipcc，正在编译 gfx1150_qwen4.hsaco ..." -ForegroundColor Green
        & $Hipcc --genco --offload-arch=gfx1150 -O3 $HipSrc -o $HsacoKernels
        if ($LASTEXITCODE -ne 0) {
            throw "hipcc 编译失败 (退出码: $LASTEXITCODE)"
        }
    }
    if (Test-Path $HsacoKernels) {
        Copy-Item $HsacoKernels (Join-Path $RocmDst "gfx1150_qwen4.hsaco") -Force
        Write-Host "  已复制 gfx1150_qwen4.hsaco" -ForegroundColor Green
    } else {
        Write-Host "  [警告] 未找到 $HsacoKernels 且未检测到 hipcc，跳过 HSACO 复制。" -ForegroundColor Yellow
    }

    $HipDllCandidates = @(
        "C:\Windows\System32\amdhip64_7.dll",
        "C:\Windows\System32\amdhip64_10.dll",
        "C:\Windows\System32\amdhip64_6.dll",
        "C:\Windows\System32\amdhip64.dll"
    )
    $HipDllCandidates += Get-ChildItem "C:\Program Files\AMD\ROCm\*\bin\amdhip64_7.dll" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -ExpandProperty FullName
    $HipDllSrc = $HipDllCandidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if ($HipDllSrc) {
        $dllName = Split-Path $HipDllSrc -Leaf
        Copy-Item $HipDllSrc (Join-Path $RocmDst $dllName) -Force
        Write-Host "  已整合 $dllName ($HipDllSrc -> runtime\rocm\$dllName)" -ForegroundColor Green
    } else {
        Write-Host "  [警告] 未在 ROCm 或 System32 中找到 amdhip64*.dll。" -ForegroundColor Yellow
    }
}

if (-not $SkipFlm) {
    Write-Host "`n=== [2/2] 整合 FastFlowLM (XDNA 2 NPU) 便携运行时 -> runtime\flm ===" -ForegroundColor Cyan
    $FlmRoots = @(
        "C:\Program Files\flm",
        "C:\Program Files (x86)\flm",
        (Join-Path $env:ProgramFiles "FastFlowLM"),
        (Join-Path $env:LOCALAPPDATA "Programs\flm")
    )
    $cmdFlm = Get-Command flm -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1
    if ($cmdFlm) {
        $cmdDir = Split-Path $cmdFlm -Parent
        if ($cmdDir -and ($cmdDir -ne $FlmDst)) {
            $FlmRoots = @($cmdDir) + $FlmRoots
        }
    }
    $FlmSrc = $FlmRoots | Where-Object { $_ -and (Test-Path (Join-Path $_ "flm.exe")) } | Select-Object -First 1
    if (-not $FlmSrc) {
        Write-Host "  [警告] 本机未检测到已安装的 FastFlowLM (flm.exe)，跳过 runtime\flm 打包。" -ForegroundColor Yellow
    } else {
        Write-Host "  源目录: $FlmSrc" -ForegroundColor Gray
        Get-ChildItem $FlmSrc -File | Where-Object {
            $_.Name -match '\.(exe|dll|json|txt|ico)$'
        } | ForEach-Object {
            Copy-Item $_.FullName (Join-Path $FlmDst $_.Name) -Force
        }
        $XclSrc = Join-Path $FlmSrc "xclbins"
        if (Test-Path $XclSrc) {
            $XclDst = Join-Path $FlmDst "xclbins"
            New-Item -ItemType Directory -Force -Path $XclDst | Out-Null
            Copy-Item (Join-Path $XclSrc "*") $XclDst -Recurse -Force
        }
        Write-Host "  已整合便携版 FastFlowLM 运行时（不含 C++ 开发头文件 include/lib/share）" -ForegroundColor Green
    }
}

if ($PackageDist) {
    Write-Host "`n=== [3/3] 生成零安装便携发布包 -> dist\TriForge-win64 ===" -ForegroundColor Cyan
    $DistDir = Join-Path $RepoRoot "dist\TriForge-win64"
    New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
    foreach ($binName in @("triforge.exe")) {
        $srcBin = Join-Path $RepoRoot "target\release\$binName"
        if (Test-Path $srcBin) {
            Copy-Item $srcBin (Join-Path $DistDir $binName) -Force
        }
    }
    $DistRuntime = Join-Path $DistDir "runtime"
    New-Item -ItemType Directory -Force -Path $DistRuntime | Out-Null
    Copy-Item (Join-Path $RuntimeRoot "rocm") $DistRuntime -Recurse -Force
    Copy-Item (Join-Path $RuntimeRoot "flm") $DistRuntime -Recurse -Force
    $BatContent = "@echo off`r`ncd /d `"%~dp0`"`r`ntriforge.exe server start --port 8000 --ui`r`n"
    Set-Content -Path (Join-Path $DistDir "start_triforge.bat") -Value $BatContent -Encoding Ascii
    Write-Host "  便携目录已生成: $DistDir" -ForegroundColor Green
}

Write-Host "`n=== 运行时整合统计 ===" -ForegroundColor Cyan
foreach ($entry in @(
    @{ Name = "runtime\rocm"; Path = $RocmDst },
    @{ Name = "runtime\flm"; Path = $FlmDst }
)) {
    $files = Get-ChildItem $entry.Path -Recurse -File -ErrorAction SilentlyContinue
    $mb = [math]::Round((($files | Measure-Object Length -Sum).Sum) / 1MB, 2)
    Write-Host ("  {0,-15} : {1,4} 个文件 | {2,7:N2} MB" -f $entry.Name, $files.Count, $mb)
}
Write-Host "  说明: 4.05 GB 的 hipcc 为编译期工具，仅将 24 KB .hsaco 产物 + 16.7 MB amdhip64_7.dll 纳入 runtime\rocm。" -ForegroundColor DarkGray
