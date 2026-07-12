#!/usr/bin/env pwsh
# build.ps1 — cross-compile the avx_math kernel module on Windows and
#            optionally deploy it to the FreeBSD VM.
#
# Usage:
#   .\build.ps1                    — build module only
#   .\build.ps1 -Deploy           — build + scp to VM
#   .\build.ps1 -Deploy -Load     — build + scp + kldload
#   .\build.ps1 -FullTest        — build + scp + kldload + test + kldunload
#   .\build.ps1 -Clean            — remove build artifacts
#

param(
    [switch]$Clean,
    [switch]$Deploy,
    [switch]$Load,
    [switch]$FullTest
)

$ProjectDir   = "D:\fbsd\avx_math_module"
$SrcDir       = "$ProjectDir\src"
$BuildDir     = "$ProjectDir\build"
$LinkDir      = "$ProjectDir\link"
$SysDir       = "D:\fbsd\fbsd_src\sys"
$ClangInc     = "C:\msys64\usr\lib\clang\21\include"
$Clang        = "C:\msys64\usr\bin\clang.exe"
$Ld           = "C:\msys64\usr\bin\ld.lld.exe"
$Make         = "C:\msys64\usr\bin\make.exe"

$VM_Addr = "localhost"
$VM_Port = "10022"
$VM_User = "root"
$VM_Dir  = "/root"

$Module     = "avx_math"
$Source     = "$SrcDir\$Module.c"
$Object     = "$BuildDir\$Module.o"
$KernelFile = "$BuildDir\$Module.ko"

# ---- Clean ----
if ($Clean) {
    Write-Host "=== Cleaning ==="
    if (Test-Path $BuildDir) {
        Remove-Item -Path $BuildDir -Recurse -Force
    }
    Write-Host "Done."
    return
}

# ---- Build ----
Write-Host "=== Building $Module kernel module ==="

# Ensure build include dir exists
if (-not (Test-Path $LinkDir\machine)) {
    Write-Host "ERROR: link/ junctions missing. Run setup first."
    Write-Host "Run: New-Item -ItemType Junction ..."
    exit 1
}

# Create build directory if needed
if (-not (Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
}

# Compile
Write-Host "Compiling $Source ..."
$cflags = @(
    "-target", "x86_64-unknown-freebsd14.4"
    "-D_KERNEL", "-DKLD_MODULE"
    "-nostdinc"
    "-isystem", $ClangInc
    "-I", $LinkDir
    "-I", $SysDir
    "-ffreestanding", "-mno-red-zone", "-fno-common"
    "-mavx", "-mavx2", "-mfma", "-mf16c"
    "-O2"
    "-c", $Source
    "-o", $Object
)

$result = & $Clang @cflags 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Compilation FAILED:"
    $result | ForEach-Object { Write-Host "  $_" }
    exit 1
}
Write-Host "  -> $Object"

# Copy .o to .ko directly (single-file module, no linking needed)
Copy-Item $Object $KernelFile -Force
Write-Host "  -> $KernelFile  ($((Get-Item $KernelFile).Length) bytes)"

& "C:\msys64\usr\bin\file.exe" $KernelFile | Write-Host

# ---- Deploy ----
if ($Deploy -or $Load -or $FullTest) {
    Write-Host ""
    Write-Host "=== Deploying to VM ==="
    & scp -P $VM_Port $KernelFile "$VM_User@$VM_Addr`:$VM_Dir/"
    if ($LASTEXITCODE -ne 0) { Write-Host "SCP failed."; exit 1 }
    Write-Host "  -> $VM_User@$VM_Addr`:$VM_Dir/$Module.ko"

    & scp -P $VM_Port "$ProjectDir\test\test_avx_math.c" "$VM_User@$VM_Addr`:$VM_Dir/"
    Write-Host "  -> $VM_User@$VM_Addr`:$VM_Dir/test_avx_math.c"
}

# ---- Load ----
if ($Load -or $FullTest) {
    Write-Host ""
    Write-Host "=== Loading module on VM ==="
    ssh -p $VM_Port $VM_User@$VM_Addr "kldload $VM_Dir/$Module.ko && kldstat -m $Module"
    if ($LASTEXITCODE -ne 0) { Write-Host "kldload failed."; exit 1 }
}

# ---- Full test ----
if ($FullTest) {
    Write-Host ""
    Write-Host "=== Compiling test on VM ==="
    ssh -p $VM_Port $VM_User@$VM_Addr "cc -O2 -o $VM_Dir/test_avx_math $VM_Dir/test_avx_math.c -lm"
    if ($LASTEXITCODE -ne 0) { Write-Host "Compilation of test failed." }

    Write-Host ""
    Write-Host "=== Running tests ==="
    ssh -p $VM_Port $VM_User@$VM_Addr "$VM_Dir/test_avx_math"

    Write-Host ""
    Write-Host "=== Unloading module ==="
    ssh -p $VM_Port $VM_User@$VM_Addr "kldunload $Module 2>/dev/null; echo unloaded"
}

Write-Host ""
Write-Host "Done."
