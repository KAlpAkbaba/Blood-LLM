[CmdletBinding()]
param(
 [Parameter(Mandatory)][string]$Archive,
 [Parameter(Mandatory)][ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$Sha256,
 [string]$InstallRoot=(Join-Path $HOME '.blood-llm'),
 [string]$BloodExe,[string]$ClangExe,[string]$StdStore
)
$ErrorActionPreference='Stop'
if(!$IsWindows -or $PSVersionTable.PSVersion.Major -lt 7){throw 'Windows PowerShell 7 required.'}
$zip=(Resolve-Path -LiteralPath $Archive).Path
if((Get-Item -LiteralPath $zip).Length -gt 64MB){throw 'Source archive exceeds 64 MiB limit'}
if((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $Sha256){throw 'Archive SHA-256 mismatch. Nothing installed.'}
$root=[IO.Path]::GetFullPath($InstallRoot)
if(!(Test-Path -LiteralPath $root)){New-Item -ItemType Directory -Path $root|Out-Null}
if((Get-Item -LiteralPath $root).Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Install root cannot be a reparse point'}
$stage=Join-Path $root ('source-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage|Out-Null
$z=[IO.Compression.ZipFile]::OpenRead($zip)
try {
 if($z.Entries.Count -gt 5000){throw 'Too many archive entries'}
 $total=0L;$seen=[Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
 foreach($entry in $z.Entries){
  $name=$entry.FullName.Replace('\','/')
  $trim=$name.TrimEnd('/')
  if(!$trim -or $name.StartsWith('/') -or $trim -notmatch '^[A-Za-z0-9._/-]+$' -or ($trim.Split('/')|Where-Object {$_ -in '.','..',''}) -or !$seen.Add($trim)){throw "Invalid or duplicate archive entry: $name"}
  $kind=($entry.ExternalAttributes -shr 16) -band 0xF000
  if($kind -notin 0,0x4000,0x8000){throw 'Unsupported archive entry type'}
  if($entry.Length -lt 0 -or $entry.Length -gt 64MB){throw 'Oversized archive entry'}
  $total+=$entry.Length;if($total -gt 128MB){throw 'Expanded archive exceeds 128 MiB'}
  $out=[IO.Path]::GetFullPath((Join-Path $stage $trim))
  if(!$out.StartsWith($stage+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)){throw 'Archive path escapes staging'}
  if($name.EndsWith('/')){New-Item -ItemType Directory -Path $out -Force|Out-Null;continue}
  [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($out))|Out-Null
  $in=$entry.Open()
  try{$f=[IO.File]::Open($out,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write);try{$in.CopyTo($f)}finally{$f.Dispose()}}finally{$in.Dispose()}
 }
}finally{$z.Dispose()}
$package=$stage
if(!(Test-Path -LiteralPath (Join-Path $package 'Install.ps1') -PathType Leaf)){
 $children=@(Get-ChildItem -LiteralPath $stage -Force)
 if($children.Count -ne 1 -or !$children[0].PSIsContainer){throw 'Archive has no unambiguous source root'}
 $package=$children[0].FullName
}
$installer=Join-Path $package 'Install.ps1'
if(!(Test-Path -LiteralPath $installer -PathType Leaf)){throw 'Archive missing Install.ps1'}
$opts=@{InstallRoot=$root}
if($BloodExe){$opts.BloodExe=$BloodExe};if($ClangExe){$opts.ClangExe=$ClangExe};if($StdStore){$opts.StdStore=$StdStore}
& $installer @opts
Write-Output "Verified source retained at $stage; previously installed versions untouched."
