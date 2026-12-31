<#
.SYNOPSIS
  拉取或探测 unsloth/Qwen4-35B-A3B-GGUF (默认锁定 UD-Q4_K_XL + 11.52 GB IQ4_NL Engram 分片)。
  -HeaderOnly: 仅通过 HTTP Range 拉取前 16 MiB / 2 MiB 的 GGUF header 用于 Phase 1 张量勘测
  -DryRun:     仅打印目标文件与磁盘检查结果，不执行下载
#>
param(
    [string]$RepoId = "unsloth/Qwen4-35B-A3B-GGUF",
    [string]$Variant = "UD-Q4_K_XL",
    [string]$DestDir = "D:\projects\TriForge\models\Qwen4-35B-A3B-GGUF",
    [string]$Endpoint = "https://hf-mirror.com",
    [switch]$HeaderOnly,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"

$Shard1 = "$Variant/Qwen4-35B-A3B-$Variant-00001-of-00002.gguf"
$Shard2 = "$Variant/Qwen4-35B-A3B-$Variant-00002-of-00002.gguf"

if ($HeaderOnly) {
    $HdrDir = Join-Path $DestDir "_headers\$Variant"
    New-Item -ItemType Directory -Force -Path $HdrDir | Out-Null
    $Out1 = Join-Path $HdrDir (Split-Path $Shard1 -Leaf)
    $Out2 = Join-Path $HdrDir (Split-Path $Shard2 -Leaf)

    Write-Host "=== [HeaderOnly] 通过 HTTP Range 探测 $Variant GGUF header ===" -ForegroundColor Cyan
    $jobs = @(
        @{ Rel = $Shard1; Out = $Out1; MaxByte = (32 * 1024 * 1024 - 1) },
        @{ Rel = $Shard2; Out = $Out2; MaxByte = (4 * 1024 * 1024 - 1) }
    )
    foreach ($j in $jobs) {
        $url = "$Endpoint/$RepoId/resolve/main/$($j.Rel)"
        if ($DryRun) {
            Write-Host "[DryRun] Range 0-$($j.MaxByte) $url -> $($j.Out)"
            continue
        }
        Write-Host "  Fetching header: $($j.Rel) (0..$($j.MaxByte) bytes)" -ForegroundColor Gray
        & curl.exe -sSL --fail --retry 3 -r "0-$($j.MaxByte)" -o "$($j.Out)" "$url"
        if ($LASTEXITCODE -ne 0) {
            throw "curl 下载 header 失败 ($url, exit=$LASTEXITCODE)"
        }
        $sz = (Get-Item $j.Out).Length
        Write-Host ("  Saved {0} ({1:N2} MiB)" -f $j.Out, ($sz / 1MB)) -ForegroundColor Green
    }
    if (-not $DryRun) {
        Write-Host "`n下一步勘测命令:" -ForegroundColor Green
        Write-Host "  .\target\release\triforge.exe inspect-gguf `"$HdrDir`" --header-only" -ForegroundColor Cyan
    }
    exit 0
}

$DriveRoot = [System.IO.Path]::GetPathRoot($DestDir)
$FreeGB = (Get-PSDrive ($DriveRoot.TrimEnd('\').TrimEnd(':'))).Free / 1GB
Write-Host ("目标磁盘 {0} 可用空间: {1:N2} GiB (需求 >= 45 GiB)" -f $DriveRoot, $FreeGB) -ForegroundColor Cyan
if ($FreeGB -lt 45) {
    throw "磁盘可用空间不足 45 GiB，请清理或指定其他 -DestDir。"
}

$hf = Get-Command hf -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1
if (-not $hf) {
    $hf = Get-Command huggingface-cli -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1
}
if (-not $hf) {
    throw "未找到 hf 或 huggingface-cli，请先安装: pip install -U huggingface_hub"
}

$env:HF_ENDPOINT = $Endpoint
$dlArgs = @("download", $RepoId, "--include", "$Variant/*.gguf", "--local-dir", $DestDir)
Write-Host "执行: HF_ENDPOINT=$Endpoint $hf $($dlArgs -join ' ')" -ForegroundColor Cyan
if ($DryRun) {
    Write-Host "[DryRun] 跳过实际下载。" -ForegroundColor Yellow
    exit 0
}
& $hf @dlArgs
if ($LASTEXITCODE -ne 0) {
    throw "模型下载未完成 (exit=$LASTEXITCODE)，可重新运行本脚本断点续传。"
}

Write-Host "`n下载完成。下一步勘测命令:" -ForegroundColor Green
Write-Host "  .\target\release\triforge.exe inspect-gguf `"$(Join-Path $DestDir $Variant)`"" -ForegroundColor Cyan
