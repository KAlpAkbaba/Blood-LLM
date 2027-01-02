[CmdletBinding(DefaultParameterSetName='Install')]
param(
 [Parameter(ParameterSetName='Install')][string]$BloodExe,
 [Parameter(ParameterSetName='Install')][string]$ClangExe,
 [Parameter(ParameterSetName='Install')][string]$StdStore,
 [Parameter(ParameterSetName='Install')][ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$ExpectedManifestSha256,
 [Parameter(Mandatory,ParameterSetName='Rollback')][switch]$Rollback,
 [string]$InstallRoot=(Join-Path $HOME '.blood-llm')
)
$ErrorActionPreference='Stop'
if(!$IsWindows -or $PSVersionTable.PSVersion.Major -lt 7){throw 'Windows x64 and PowerShell 7 required. See BUILD.md for other research paths.'}
function Digest([string]$Path){(Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()}
function SafeId([string]$Id){if($Id -notmatch '^v?[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z][0-9A-Za-z.-]*)?$'){throw 'Invalid version identifier'};$Id}
function ResolveFile([string]$Value,[string]$Exe){
 if(!$Value){$c=Get-Command $Exe -CommandType Application -ErrorAction SilentlyContinue|Select-Object -First 1;if($c){$Value=$c.Source}}
 if(!$Value -or !(Test-Path -LiteralPath $Value -PathType Leaf)){throw "Missing $Exe. Install the official prerequisite or supply its path; see BUILD.md."}
 (Resolve-Path -LiteralPath $Value).Path
}
function AssertNotReparse([string]$Path){if((Get-Item -LiteralPath $Path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw "Reparse point not accepted: $Path"}}
$root=[IO.Path]::GetFullPath($InstallRoot)
if(!(Test-Path -LiteralPath $root)){New-Item -ItemType Directory -Path $root|Out-Null}
AssertNotReparse $root
$versions=Join-Path $root 'versions'
if(!(Test-Path -LiteralPath $versions)){New-Item -ItemType Directory -Path $versions|Out-Null}
AssertNotReparse $versions
$marker=Join-Path $root 'current.json'
function GetInstalled([string]$Id){
 $id=SafeId $Id;$dir=Join-Path $versions $id
 if(!(Test-Path -LiteralPath $dir -PathType Container)){throw "Version not installed: $id"}
 AssertNotReparse $dir
 $m=Get-Content -LiteralPath (Join-Path $dir 'installed.json') -Raw|ConvertFrom-Json
 if($m.version -cne $id -or $m.executable -cne 'cpu/Corpus-Blood.exe' -or $m.executable_sha256 -notmatch '^[0-9a-f]{64}$'){throw 'Malformed installed metadata'}
 $exe=Join-Path $dir 'cpu/Corpus-Blood.exe'
 AssertNotReparse $exe
 if((Digest $exe) -cne $m.executable_sha256){throw "Installed executable SHA-256 mismatch: $id"}
 $m
}
function WriteCurrent([string]$Id,[string]$Previous){
 $m=@{current=(SafeId $Id);previous=if($Previous){SafeId $Previous}else{$null}}
 $tmp=Join-Path $root ('current-'+[guid]::NewGuid().ToString('N')+'.tmp')
 [IO.File]::WriteAllText($tmp,($m|ConvertTo-Json -Compress),[Text.UTF8Encoding]::new($false))
 [IO.File]::Move($tmp,$marker,$true)
}
$prior=$null
if(Test-Path -LiteralPath $marker){AssertNotReparse $marker;$prior=Get-Content -LiteralPath $marker -Raw|ConvertFrom-Json;$null=GetInstalled $prior.current}
if($Rollback){
 if(!$prior -or !$prior.previous){throw 'No previous installed version is available.'}
 $m=GetInstalled $prior.previous
 WriteCurrent $m.version $prior.current
 Write-Output "Rolled back to $($m.version). Previous version retained."
 return
}
$src=[IO.Path]::GetFullPath($PSScriptRoot)
$manifest=Join-Path $src 'SHA256SUMS.txt'
if(!(Test-Path -LiteralPath $manifest -PathType Leaf)){throw 'Source SHA256SUMS.txt missing'}
$manifestDigest=Digest $manifest
if($ExpectedManifestSha256 -and $manifestDigest -cne $ExpectedManifestSha256.ToLowerInvariant()){throw 'Source manifest SHA-256 mismatch'}
$seen=[Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
foreach($line in [IO.File]::ReadAllLines($manifest)){
 if($line -notmatch '^([A-Fa-f0-9]{64})  ([A-Za-z0-9._/-]+)$'){throw 'Malformed source manifest row'}
 $hash=$Matches[1].ToLowerInvariant();$rel=$Matches[2]
 if($rel.StartsWith('/') -or ($rel.Split('/')|Where-Object {$_ -in '.','..',''}) -or !$seen.Add($rel)){throw "Unsafe or duplicate source path: $rel"}
 $file=[IO.Path]::GetFullPath((Join-Path $src $rel))
 if(!$file.StartsWith($src+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)){throw 'Source path outside package'}
 if(!(Test-Path -LiteralPath $file -PathType Leaf)){throw "Missing source file: $rel"}
 AssertNotReparse $file
 if((Digest $file) -cne $hash){throw "Source SHA-256 mismatch: $rel"}
}
foreach($required in 'VERSION','Build.ps1','tests/Smoke-CPU.ps1','cpu/main.blood','cpu/corpus_main.blood','cpu/demo/train.txt','cpu/demo/validation.txt','cpu/demo/test.txt','Install.ps1'){if(!$seen.Contains($required)){throw "Manifest omits $required"}}
$ver=SafeId ((Get-Content -LiteralPath (Join-Path $src 'VERSION') -Raw).Trim())
$dest=Join-Path $versions $ver
if(Test-Path -LiteralPath $dest){
 $m=GetInstalled $ver
 if($m.source_manifest_sha256 -cne $manifestDigest){throw 'Same version has different source manifest; use a new release version.'}
 if(!$prior -or $prior.current -cne $ver){WriteCurrent $ver $(if($prior){$prior.current})}
 Write-Output "$ver already verified and active. No reinstall."
 return
}
$blood=ResolveFile $BloodExe 'blood.exe';$clang=ResolveFile $ClangExe 'clang.exe'
if(!$StdStore){$StdStore=$env:BLOOD_STD_STORE}
if(!$StdStore){$StdStore=Join-Path (Split-Path -Parent (Split-Path -Parent $blood)) 'share/blood/std-store'}
if(!(Test-Path -LiteralPath $StdStore -PathType Container)){throw 'Blood standard store not found. Supply -StdStore; see BUILD.md.'}
$std=(Resolve-Path -LiteralPath $StdStore).Path
if(!$env:INCLUDE -or !$env:LIB){throw 'Open a Visual Studio x64 Developer PowerShell first.'}
$stage=Join-Path $versions ('.stage-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage|Out-Null
$envNames=@('BLOOD_CC','PATH','BLOOD_JOBS','BLOOD_TOOLCHAIN','BLOOD_STD_STORE','TEMP','TMP','CUDA_VISIBLE_DEVICES')
$saved=@{};foreach($name in $envNames){$saved[$name]=[Environment]::GetEnvironmentVariable($name,'Process')}
try {
 & (Join-Path $src 'Build.ps1') -Target cpu -BloodExe $blood -ClangExe $clang -StdStore $std -BuildRoot $stage
 $exe=Join-Path $stage 'cpu/Corpus-Blood.exe'
 & (Join-Path $src 'tests/Smoke-CPU.ps1') -Executable $exe -OutputRoot (Join-Path $stage 'checks')
 $meta=[ordered]@{version=$ver;source_manifest_sha256=$manifestDigest;executable='cpu/Corpus-Blood.exe';executable_sha256=(Digest $exe);smoke='passed'}
 [IO.File]::WriteAllText((Join-Path $stage 'installed.json'),($meta|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
 if([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($stage)) -cne [IO.Path]::GetFullPath($versions) -or [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($dest)) -cne [IO.Path]::GetFullPath($versions)){throw 'Release directory boundary'}
 [IO.Directory]::Move($stage,$dest)
 $null=GetInstalled $ver
 WriteCurrent $ver $(if($prior){$prior.current})
 Write-Output "Installed $ver. SHA-256 verified; CPU smoke passed; any previous version retained."
 Write-Output "Executable: $dest/cpu/Corpus-Blood.exe"
}finally{foreach($name in $envNames){[Environment]::SetEnvironmentVariable($name,$saved[$name],'Process')}}
