param([string]$AlignmentName = 'alignment-denoised')
$ErrorActionPreference = 'Stop'
$root = 'runs/browning_1889'
$align = Join-Path $root $AlignmentName
if (Test-Path -LiteralPath $align) { throw 'Alignment folder exists; preserve it and choose a new run folder.' }
New-Item -ItemType Directory -Force $align | Out-Null
$ffmpeg = '.tools/aligner/Library/bin/ffmpeg.exe'
$audio = Join-Path $root 'browning_restored.wav'
if (-not (Test-Path -LiteralPath $audio)) { throw 'Run tools/restore_browning_1889.ps1 first.' }
& $ffmpeg -v error -nostdin -y -i $audio -t 15 -ac 1 -ar 16000 -c:a pcm_s16le (Join-Path $align 'poem.wav')
& $ffmpeg -v error -nostdin -y -i $audio -ss 15 -t 19 -ac 1 -ar 16000 -c:a pcm_s16le (Join-Path $align 'apology.wav')
$poem = 'I sprang to the saddle and Joris and he I galloped Dirck galloped we galloped all three speed echoed the wall to us galloping through speed echoed the then the gate shut behind us the lights sank to rest'
$apology = 'I am terribly sorry but I can not remember my own verses but one thing that I shall remember all my life is the astonishing sensation produced by your wonderful invention'
Set-Content -LiteralPath (Join-Path $align 'poem.lab') -Value $poem -Encoding utf8
Set-Content -LiteralPath (Join-Path $align 'apology.lab') -Value $apology -Encoding utf8
$env:MAMBA_ROOT_PREFIX = Join-Path (Get-Location) '.tools/mamba'
$env:MFA_ROOT_DIR = Join-Path (Get-Location) '.tools/mfa'
$mfa = '.tools/micromamba/micromamba.exe'
& $mfa run -p '.tools/aligner' python 'tools/run_mfa.py' align_one --config_path 'configs/browning_mfa.yaml' (Join-Path $align 'poem.wav') (Join-Path $align 'poem.lab') english_us_arpa english_us_arpa (Join-Path $align 'poem.TextGrid') --output_format long_textgrid --no_use_mp
if ($LASTEXITCODE -ne 0) { throw 'Poem alignment failed; inspect the raw cylinder and transcript.' }
& $mfa run -p '.tools/aligner' python 'tools/run_mfa.py' align_one --config_path 'configs/browning_mfa.yaml' (Join-Path $align 'apology.wav') (Join-Path $align 'apology.lab') english_us_arpa english_us_arpa (Join-Path $align 'apology.TextGrid') --output_format long_textgrid --no_use_mp
if ($LASTEXITCODE -ne 0) { throw 'Apology alignment failed; inspect the raw cylinder and transcript.' }
Write-Host "Created denoised-audio MFA TextGrids in $align. Word and speaker timing still needs human review."
