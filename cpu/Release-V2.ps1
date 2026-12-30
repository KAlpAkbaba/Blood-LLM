[CmdletBinding()]
param(
 [Parameter(Mandatory=$true)][ValidateSet('trainfile','resumefile','inferfile','help')][string]$Mode,
 [string]$TrainFile,[string]$ValidationFile,[string]$TestFile,
 [ValidateRange(1,128)][int]$Steps=4,
 [ValidateRange(0,4294967295)][long]$Seed=42,
 [ValidateRange(16,64)][int]$Context=64,
 [string]$Checkpoint,[string]$Prompt,[ValidateRange(1,16)][int]$MaxNewBytes=8
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $PSScriptRoot).Path
if($Mode -eq 'help'){
 'User corpus FP64 training: -Mode trainfile -TrainFile FILE -ValidationFile FILE -TestFile FILE -Steps 4 -Seed 42 -Context 64'
 'Resume: -Mode resumefile -Checkpoint PATH -TrainFile FILE -ValidationFile FILE -TestFile FILE -Steps 4 -Seed 42 -Context 64'
 'Inference from user-corpus checkpoint: -Mode inferfile -Checkpoint PATH -Prompt "text" -MaxNewBytes 8'
 return
}
$exe="$root\Corpus-Blood.exe";if(!(Test-Path -LiteralPath $exe -PathType Leaf)){throw 'Native Corpus-Blood executable not yet built.'}
if((Get-PSDrive C).Free -lt 15GB){throw 'C free space below safety floor 15 GiB.'}
$argv=@($Mode)
$identities=[ordered]@{}
$ck=$null
function Select-LocalFile([string]$path){
 if([string]::IsNullOrWhiteSpace($path)){throw 'Explicit file path required.'}
 $item=Get-Item -LiteralPath $path -ErrorAction Stop
 if($item -isnot [IO.FileInfo]){throw 'Select a local file, not a directory.'}
 $item.FullName
}
if($Mode -eq 'inferfile'){
 if(!$Prompt){throw 'Provide a nonempty UTF8 prompt.'}
 if($TrainFile -or $ValidationFile -or $TestFile){throw 'Inference requires only saved checkpoint; no corpus files are read.'}
 $ck=Select-LocalFile $Checkpoint
 $utf8=[Text.UTF8Encoding]::new($false,$true)
 if($utf8.GetByteCount($Prompt)+1+$MaxNewBytes -gt 64){throw 'Prompt + BOS + generation exceeds maximum 64 bytes. Native checkpoint may enforce smaller context.'}
 $argv+=@($ck,$Prompt,$MaxNewBytes.ToString([Globalization.CultureInfo]::InvariantCulture))
}else{
 if($Prompt){throw 'Prompt is inference-only.'}
 if($Mode -eq 'resumefile'){$ck=Select-LocalFile $Checkpoint;$argv+=@($ck)}elseif($Checkpoint){throw 'Use resumefile for a checkpoint.'}
 $paths=@(Select-LocalFile $TrainFile;Select-LocalFile $ValidationFile;Select-LocalFile $TestFile)
 if(@($paths|Sort-Object -Unique).Count -ne 3){throw 'Train, validation and test must be separate explicit files.'}
 foreach($i in 0..2){
   $path=$paths[$i];$length=(Get-Item -LiteralPath $path).Length
   if($length -lt 1 -or $length -gt 131072){throw "Corpus file must be 1..131072 bytes: $path"}
   $role=@('train','validation','test')[$i]
   $identities[$role]=[ordered]@{path=$path;bytes=$length;sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash}
 }
 $argv+=$paths
 $argv+=@($Steps.ToString([Globalization.CultureInfo]::InvariantCulture),$Seed.ToString([Globalization.CultureInfo]::InvariantCulture),$Context.ToString([Globalization.CultureInfo]::InvariantCulture))
}
$runs="$root\runs";New-Item -ItemType Directory -Path $runs -Force|Out-Null
$run="$runs\$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')-$Mode";New-Item -ItemType Directory -Path $run|Out-Null
$info=[Diagnostics.ProcessStartInfo]::new();$info.FileName=$exe;$info.WorkingDirectory=$run;$info.UseShellExecute=$false;$info.CreateNoWindow=$true;$info.RedirectStandardOutput=$true;$info.RedirectStandardError=$true
$info.Environment['CUDA_VISIBLE_DEVICES']='';$info.Environment['TEMP']=$runs;$info.Environment['TMP']=$runs
foreach($arg in $argv){$info.ArgumentList.Add($arg)}
$process=[Diagnostics.Process]::new();$process.StartInfo=$info;$sw=[Diagnostics.Stopwatch]::StartNew();if(!$process.Start()){throw 'Engine start failed'}
$out=$process.StandardOutput.ReadToEndAsync();$err=$process.StandardError.ReadToEndAsync()
if(!$process.WaitForExit(120000)){$process.Kill($true);$process.WaitForExit();$timed=$true}else{$timed=$false}
$sw.Stop();$stdout=$out.GetAwaiter().GetResult();$stderr=$err.GetAwaiter().GetResult();$exit=$process.ExitCode;$process.Dispose()
$stdout|Set-Content "$run\engine.stdout.txt" -Encoding utf8;$stderr|Set-Content "$run\engine.stderr.txt" -Encoding utf8
$unchanged=$true
foreach($role in $identities.Keys){
 $id=$identities[$role]
 $after=(Get-FileHash -LiteralPath $id.path -Algorithm SHA256).Hash
 $match=[regex]::Match($stdout,"(?m)^SHA256,$role,([a-fA-F0-9]{64})\s*$")
 if($after -ne $id.sha256 -or ($exit -eq 0 -and (!$match.Success -or $match.Groups[1].Value -ne $id.sha256))){$unchanged=$false}
}
[ordered]@{mode=$Mode;corpus=$identities;steps=if($Mode -eq 'inferfile'){$null}else{$Steps};seed=if($Mode -eq 'inferfile'){$null}else{$Seed};context=if($Mode -eq 'inferfile'){$null}else{$Context};checkpoint=$ck;checkpoint_sha256=if($ck){(Get-FileHash -LiteralPath $ck).Hash}else{$null};model='FP64, 98,688 weights, full byte';corpus_hash_match=$unchanged;exit=$exit;timed_out=$timed;elapsed_seconds=$sw.Elapsed.TotalSeconds}|ConvertTo-Json -Depth 5|Set-Content "$run\run-info.json" -Encoding utf8
Get-ChildItem $run -File|Where-Object Name -ne 'SHA256SUMS.txt'|Sort-Object Name|ForEach-Object{"$((Get-FileHash -LiteralPath $_.FullName).Hash)  $($_.Name)"}|Set-Content "$run\SHA256SUMS.txt" -Encoding ascii
if($exit -ne 0 -or $timed -or !$unchanged){throw "Native run stopped (exit=$exit, timeout=$timed, corpus hash match=$unchanged); see $run"}
$stdout.Trim()
if($Mode -eq 'inferfile'){
 $data=[IO.File]::ReadAllBytes("$run\continuation.bin")
 try{$preview=$utf8.GetString($data);'Raw continuation preview (JSON escaped): '+($preview|ConvertTo-Json -Compress)}catch{'Invalid UTF8 continuation, exact raw saved. Hex: '+[Convert]::ToHexString($data)}
}else{'Checkpoint: '+(Join-Path $run 'trained.blmd')}
'Run files: '+$run

