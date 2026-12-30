[CmdletBinding()]
param(
 [Parameter(Mandatory)][ValidateSet('cpu','gpu-train-1320','gpu-train-18048','gpu-infer-98688','cpu-1320','cpu-18048','cpu-98688','corpus-trace','cpu-1m','cpu-bench-1m','gpu-train-1m-fp64','gpu-train-10m-fp64','gpu-loader-1m-fp64','quality-10m-fp64','cpu-online-kv-1m','cpu-online-kv-1m-memory')][string]$Target,
 [Parameter(Mandatory)][string]$BloodExe,
 [Parameter(Mandatory)][string]$ClangExe,
 [Parameter(Mandatory)][string]$StdStore,
 [string]$BuildRoot
)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$projects=@{cpu='cpu';'gpu-train-1320'='experiments/gpu-train-1320';'gpu-train-18048'='experiments/gpu-train-18048';'gpu-infer-98688'='experiments/gpu-infer-98688';'cpu-1320'='fixtures/cpu-1320';'cpu-18048'='fixtures/cpu-18048';'cpu-98688'='fixtures/cpu-98688';'corpus-trace'='tests/corpus-trace';'cpu-1m'='fixtures/cpu-1m';'cpu-bench-1m'='experiments/cpu-bench-1m';'gpu-train-1m-fp64'='experiments/gpu-train-1m-fp64';'gpu-train-10m-fp64'='experiments/gpu-train-10m-fp64';'gpu-loader-1m-fp64'='experiments/gpu-loader-1m-fp64';'quality-10m-fp64'='experiments/quality-10m-fp64';'cpu-online-kv-1m'='experiments/cpu-online-kv-1m';'cpu-online-kv-1m-memory'='experiments/cpu-online-kv-1m-memory'}
$blood=(Resolve-Path -LiteralPath $BloodExe).Path;$clang=(Resolve-Path -LiteralPath $ClangExe).Path;$std=(Resolve-Path -LiteralPath $StdStore).Path
if(!$BuildRoot){$BuildRoot=Join-Path $root 'build'}
$build=New-Item -ItemType Directory -Path $BuildRoot -Force
$targetdir=New-Item -ItemType Directory -Path (Join-Path $build.FullName $Target) -Force
$temp=New-Item -ItemType Directory -Path (Join-Path $targetdir.FullName 'tmp') -Force
$exe=Join-Path $targetdir.FullName $(if($Target -eq 'cpu'){'Corpus-Blood.exe'}else{'model.exe'})
$env:BLOOD_CC=$clang;$env:PATH="$(Split-Path -Parent $clang);"+$env:PATH;$env:BLOOD_JOBS='1';$env:BLOOD_TOOLCHAIN='local';$env:BLOOD_STD_STORE=$std;$env:TEMP=$temp.FullName;$env:TMP=$env:TEMP
Push-Location (Join-Path $root $projects[$Target]);try{& $blood --db (Join-Path $targetdir.FullName 'cache') build aktivra.main --release --opt 3 --offline -o $exe;if($LASTEXITCODE){throw "Build failed: $LASTEXITCODE"}}finally{Pop-Location}
Write-Output $exe

