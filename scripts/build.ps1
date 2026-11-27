$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'build'

if (-not (Test-Path (Join-Path $root 'pipeline\bridge.cpp'))) {
    throw "repository root not found: $root"
}

$mingw = 'D:\mingw64\bin'
if (Test-Path $mingw) {
    $env:PATH = "$mingw;$env:PATH"
}

$riscvBin = $env:RISCV_TOOLCHAIN_BIN
if (-not $riscvBin) {
    $candidates = @(
        'D:\Code\.toolchains\riscv32\mingw64\bin',
        'C:\msys64\mingw64\bin',
        'C:\riscv\bin'
    )
    foreach ($candidate in $candidates) {
        if (Test-Path (Join-Path $candidate 'riscv32-unknown-elf-gcc.exe')) {
            $riscvBin = $candidate
            break
        }
    }
}
if (-not $riscvBin) {
    throw 'RISC-V toolchain not found; set RISCV_TOOLCHAIN_BIN'
}
$env:PATH = "$riscvBin;$env:PATH"

$gcc = 'gcc'
$gxx = 'g++'
$ar = 'ar'
$riscvGcc = Join-Path $riscvBin 'riscv32-unknown-elf-gcc.exe'
$riscvObjcopy = Join-Path $riscvBin 'riscv32-unknown-elf-objcopy.exe'

foreach ($tool in @($gcc, $gxx, $riscvGcc, $riscvObjcopy)) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "tool not found: $tool"
    }
}

if (Test-Path $build) {
    Remove-Item $build -Recurse -Force
}
foreach ($directory in @('minidb\obj', 'tinygpt\obj', 'pipeline', 'riscv-emu', 'guest')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $build $directory) | Out-Null
}

$minidbRoot = Join-Path $root 'components\minidb'
$minidbSrc = Join-Path $minidbRoot 'src'
$minidbInclude = Join-Path $minidbRoot 'include'
$minidbObjects = @()
Write-Output 'building MiniDB'
foreach ($name in @('util', 'platform', 'skiplist', 'bloom', 'wal', 'sstable', 'db')) {
    $object = Join-Path $build "minidb\obj\$name.o"
    & $gxx -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter `
        -I $minidbInclude -I $minidbSrc `
        -c (Join-Path $minidbSrc "$name.cpp") -o $object
    if ($LASTEXITCODE -ne 0) { throw "MiniDB compile failed: $name" }
    $minidbObjects += $object
}
$minidbLib = Join-Path $build 'minidb\libminidb.a'
& $ar rcs $minidbLib @minidbObjects
if ($LASTEXITCODE -ne 0) { throw 'MiniDB archive failed' }

$tinyRoot = Join-Path $root 'components\tinygpt-c'
$tinyInclude = Join-Path $tinyRoot 'include'
$tinyObjects = @()
Write-Output 'building TinyGPT-C'
foreach ($source in Get-ChildItem (Join-Path $tinyRoot 'src') -Filter '*.c') {
    if ($source.Name -eq 'main.c') {
        continue
    }
    $object = Join-Path $build ("tinygpt\obj\" + $source.BaseName + '.o')
    & $gcc -O3 -march=native -std=c11 -fopenmp -Wall -Wextra -Wno-unused-parameter `
        -I $tinyInclude -c $source.FullName -o $object
    if ($LASTEXITCODE -ne 0) { throw "TinyGPT compile failed: $($source.Name)" }
    $tinyObjects += $object
}

Write-Output 'building pipeline bridge'
$bridge = Join-Path $build 'pipeline\bridge.exe'
& $gxx -std=c++17 -O2 -fopenmp -static -static-libgcc -static-libstdc++ `
    -I $minidbInclude -I $tinyInclude `
    (Join-Path $root 'pipeline\bridge.cpp') @tinyObjects $minidbLib `
    -o $bridge -lwinpthread -lm
if ($LASTEXITCODE -ne 0) { throw 'bridge link failed' }

$riscvRoot = Join-Path $root 'components\riscv-emu'
$riscvSrc = Join-Path $riscvRoot 'src'
$riscvInclude = Join-Path $riscvRoot 'include'
$rvObjects = @()
Write-Output 'building RISC-V emulator with MiniDB host syscall'
foreach ($name in @('main', 'cpu', 'memory', 'hostdb')) {
    $object = Join-Path $build "riscv-emu\$name.o"
    & $gcc -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -D__USE_MINGW_ANSI_STDIO=1 `
        -I $riscvInclude -I $minidbInclude `
        -c (Join-Path $riscvSrc "$name.c") -o $object
    if ($LASTEXITCODE -ne 0) { throw "emulator compile failed: $name" }
    $rvObjects += $object
}
$rv32emu = Join-Path $build 'riscv-emu\rv32emu.exe'
& $gxx -static -static-libgcc -static-libstdc++ @rvObjects $minidbLib -o $rv32emu -lwinpthread
if ($LASTEXITCODE -ne 0) { throw 'emulator link failed' }

Write-Output 'building RV32I guest'
$guestDir = Join-Path $build 'guest'
$guestElf = Join-Path $guestDir 'read_db.elf'
$guestBin = Join-Path $guestDir 'read_db.bin'
$linker = Join-Path $root 'guest\link.ld'
$guestArgs = @(
    '-march=rv32i', '-mabi=ilp32', '-O2', '-ffreestanding', '-fno-builtin',
    '-fno-pie', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables',
    '-mno-relax', '-msmall-data-limit=0', '-nostdlib',
    "-Wl,-T,$linker", '-Wl,--no-relax', '-Wl,--build-id=none', '-Wl,-e,_start',
    (Join-Path $root 'guest\read_db.c'), '-o', $guestElf
)
& $riscvGcc @guestArgs
if ($LASTEXITCODE -ne 0) { throw 'guest compile failed' }
& $riscvObjcopy -O binary $guestElf $guestBin
if ($LASTEXITCODE -ne 0) { throw 'guest objcopy failed' }

$model = Join-Path $tinyRoot 'assets\model.bin'
if (-not (Test-Path $model)) {
    Write-Output "warning: model weights missing at $model"
}

Write-Output "built: $bridge"
Write-Output "built: $rv32emu"
Write-Output "built: $guestBin"
Write-Output "guest size: $((Get-Item $guestBin).Length) bytes"
