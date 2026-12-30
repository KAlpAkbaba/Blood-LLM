[CmdletBinding()]
param([Parameter(Mandatory)][string]$Executable,[Parameter(Mandatory)][string]$OutputRoot)
$ErrorActionPreference='Stop';$pkg=Join-Path $PSScriptRoot '..\cpu';$exe=(Resolve-Path -LiteralPath $Executable).Path
$base=New-Item -ItemType Directory $OutputRoot -Force;$dir=New-Item -ItemType Directory (Join-Path $base.FullName ('cpu-smoke-'+[guid]::NewGuid().ToString('N')))
$paths=@('train','validation','test'|%{(Resolve-Path (Join-Path $pkg "demo/$_.txt")).Path})
$env:CUDA_VISIBLE_DEVICES='';$env:TEMP=$dir.FullName;$env:TMP=$env:TEMP
Push-Location $dir.FullName;try{& $exe trainfile @paths 2 42 16;if($LASTEXITCODE){throw 'Training failed'};if(!(Test-Path trained.blmd)){throw 'No checkpoint'};$ck=(Resolve-Path trained.blmd).Path; & $exe inferfile $ck 'Cay' 5;if($LASTEXITCODE){throw 'Inference failed'};if((Get-Item continuation.bin).Length -ne 5){throw 'Unexpected continuation length'};Get-FileHash -LiteralPath trained.blmd,continuation.bin | Format-Table;Write-Output 'CPU smoke passed.'}finally{Pop-Location}
