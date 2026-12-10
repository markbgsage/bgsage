param(
    [string]$Python = "C:\Users\mghig\AppData\Local\Programs\Python\Python314\python.exe",
    [string]$Target = "all",
    [int]$Jobs = 16
)
$ErrorActionPreference = 'Stop'
$expDir = $PSScriptRoot
$buildDir = Join-Path $expDir "build"
$pybind = (& $Python -m pybind11 --cmakedir).Trim()
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vsRoot = (& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
$vcvars = Join-Path $vsRoot 'VC/Auxiliary/Build/vcvars64.bat'
$compilerEnv = & $env:ComSpec /c "`"$vcvars`" >nul && set"
if ($LASTEXITCODE -ne 0) { throw 'MSVC environment setup failed' }
foreach ($line in $compilerEnv) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}
$cmake = Join-Path $vsRoot 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
$ninja = Join-Path $vsRoot 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
& $cmake -S $expDir -B $buildDir -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_MAKE_PROGRAM=$ninja" -DCMAKE_CXX_COMPILER=cl -DPYBIND11_FINDPYTHON=ON "-DPython_EXECUTABLE=$Python" "-Dpybind11_DIR=$pybind"
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
if ($Target -eq "all") {
    & $cmake --build $buildDir --parallel $Jobs
} else {
    & $cmake --build $buildDir --target $Target --parallel $Jobs
}
if ($LASTEXITCODE -ne 0) { throw 'Native compilation failed' }
