# Build the x86 plug-in that bgsage.xg_direct loads into its own XG process.
$ErrorActionPreference = 'Stop'
$engineRoot = Split-Path -Parent $PSScriptRoot
$buildPath = Join-Path $engineRoot 'build'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vsRoot = (& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
if (-not $vsRoot) { throw 'MSVC C++ toolchain not found' }
$vcvars = Join-Path $vsRoot.Trim() 'VC/Auxiliary/Build/vcvarsamd64_x86.bat'
$compilerEnvironment = & $env:ComSpec /c "`"$vcvars`" >nul && set"
if ($LASTEXITCODE -ne 0) { throw 'MSVC environment initialization failed' }
foreach ($line in $compilerEnvironment) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}
$objects = (New-Item -ItemType Directory -Force -Path (Join-Path $buildPath 'xg_direct')).FullName
Push-Location $objects
try {
    cl.exe /nologo /W4 /WX /O2 /MT /LD (Join-Path $engineRoot 'cpp/xg_direct/bridge.cpp') /link "/OUT:$buildPath\xg_local.dll"
    if ($LASTEXITCODE) { throw 'Plug-in build failed' }
    dumpbin.exe /nologo /exports "$buildPath\xg_local.dll" | Select-String 'Dice'
} finally {
    Pop-Location
}
