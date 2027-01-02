<#
.SYNOPSIS
  在 Windows 11 (AMD Ryzen AI 9 H 365 + Radeon 880M gfx1150 + XDNA 2 NPU) 上零网络依赖离线编译 TriForge 裸金属引擎 (`triforge.exe`，内嵌可视化 Web UI) 与 RDNA 3.5 Wave32 HIP 机器码。
  默认沿用 `.cargo/config.toml` 的 AVX2+FMA+F16C 便携基线并依靠运行时动态分派 Zen 5 AVX-512；传入 `-NativeZen5` 时启用 `-C target-cpu=znver5` 本机极限专有构建。
#>
param(
    [switch]$NativeZen5
)
$ErrorActionPreference = "Stop"

# 自动解除解压文件的 Windows Mark-of-the-Web 标记，避免后续运行重复弹出安全确认
Get-ChildItem -Path $PSScriptRoot -Filter "*.ps1" -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue

Write-Host "=== [1/3] 检查 Rust (x86_64-pc-windows-msvc) 编译工具链 ===" -ForegroundColor Cyan
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "未检测到 cargo，请先运行: winget install --id Rustlang.Rustup -e" -ForegroundColor Yellow
    exit 1
}
rustc --version
cargo --version

Write-Host "=== [2/3] 编译 Radeon 880M (gfx1150) Wave32 融合 HIP 内核 (若已安装 HIP SDK / rocm-sdk) ===" -ForegroundColor Cyan
$HipccPath = (Get-Command hipcc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1)
if (-not $HipccPath -and $env:HIP_PATH) {
    $cand = Join-Path $env:HIP_PATH "bin\hipcc.exe"
    if (Test-Path $cand) { $HipccPath = $cand }
}
if (-not $HipccPath) {
    $cand = Get-ChildItem "C:\Program Files\AMD\ROCm\*\bin\hipcc.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -ExpandProperty FullName -First 1
    if ($cand) { $HipccPath = $cand }
}
if ($HipccPath) {
    Write-Host "检测到 hipcc: $HipccPath，正在生成 gfx1150 原生 HSACO 机器码..." -ForegroundColor Green
    & $HipccPath --genco --offload-arch=gfx1150 -O3 `
        ".\kernels\gfx1150_qwen4.hip" `
        -o ".\kernels\gfx1150_qwen4.hsaco"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[警告] hipcc 编译返回非零退出码 ($LASTEXITCODE)，将继续编译 CPU + NPU 裸金属主程序。" -ForegroundColor Yellow
    } else {
        Write-Host "已生成 .\kernels\gfx1150_qwen4.hsaco" -ForegroundColor Green
        New-Item -ItemType Directory -Force -Path ".\runtime\rocm" | Out-Null
        Copy-Item ".\kernels\gfx1150_qwen4.hsaco" ".\runtime\rocm\gfx1150_qwen4.hsaco" -Force
        Write-Host "已同步更新 .\runtime\rocm\gfx1150_qwen4.hsaco" -ForegroundColor Green
    }
} else {
    Write-Host "[提示] 未在 PATH 中检测到 hipcc；将编译 Zen 5 AVX-512 (VBMI + VNNI + BF16) 原生二进制，运行时仍可动态探测 amdhip64.dll。" -ForegroundColor Yellow
}

$RustHost = (rustc -vV | Select-String '^host:').Line
if ($NativeZen5) {
    Write-Host "=== [3/3] 零外部依赖离线编译 Zen 5 专有指令集 (-NativeZen5: target-cpu=znver5, LTO=fat) Release 可执行文件 ===" -ForegroundColor Cyan
    if ($RustHost -match 'windows-gnu') {
        $env:RUSTFLAGS = "-C target-cpu=znver5 -C link-arg=-Wl,--stack,16777216"
    } else {
        $env:RUSTFLAGS = "-C target-cpu=znver5 -C link-arg=/STACK:16777216"
    }
} else {
    Write-Host "=== [3/3] 零外部依赖离线编译 AVX2 便携基线 + 运行时 AVX-512 动态分派 (LTO=fat) Release 可执行文件 ===" -ForegroundColor Cyan
    Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
}
& cargo build --release --offline --bins
if ($LASTEXITCODE -ne 0) {
    Write-Error "cargo build 编译失败 (退出码: $LASTEXITCODE)，已中止后续自检步骤。"
    exit $LASTEXITCODE
}

$TriForgeExe = ".\target\release\triforge.exe"
if (-not (Test-Path $TriForgeExe)) {
    Write-Error "未找到编译产物 $TriForgeExe"
    exit 1
}

Write-Host "`n构建完成 (0 外部 crates.io 依赖)，正在执行 TriForge 状态自检与模型准入核验..." -ForegroundColor Green
& $TriForgeExe status
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $TriForgeExe model list --verbose

Write-Host "`n可执行以下命令后台启动服务并在浏览器打开可视化控制台:" -ForegroundColor Cyan
Write-Host "  .\target\release\triforge.exe server start --port 8000 --ui" -ForegroundColor White
