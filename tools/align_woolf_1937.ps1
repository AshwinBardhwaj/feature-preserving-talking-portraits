# Forced alignment of the Virginia Woolf 1937 excerpt, the same way as tools/align_browning_1889.ps1:
# MFA align_one, english_us_arpa acoustic model and dictionary, long TextGrid output.
# One segment (the whole 40.2 s excerpt); the audio is the uncleaned mono 16 kHz copy.
# Run from the project root:  powershell -File tools/align_woolf_1937.ps1
param([string]$AlignmentName = 'alignment')
$ErrorActionPreference = 'Stop'
$root = 'runs/woolf_1937'
$align = Join-Path $root $AlignmentName
if (Test-Path -LiteralPath $align) { throw 'Alignment folder exists; preserve it and choose a new name.' }
$audio = Join-Path $root 'audio/woolf_excerpt_mono16k.wav'
$transcript = Join-Path $root 'transcript/woolf_excerpt_transcript.txt'
if (-not (Test-Path -LiteralPath $audio)) { throw 'Run tools/prepare_woolf_1937.py first.' }
New-Item -ItemType Directory -Force $align | Out-Null
Copy-Item -LiteralPath $audio -Destination (Join-Path $align 'woolf.wav')
# The .lab is the reviewed transcript in lower case with punctuation removed.
$text = (Get-Content -LiteralPath $transcript -Raw).ToLower() -replace "[^a-z' ]", ' ' -replace '\s+', ' '
# ASCII, not utf8: Windows PowerShell's utf8 writes a byte-order mark, which MFA reads as part of the first word.
[System.IO.File]::WriteAllText((Join-Path (Get-Location) (Join-Path $align 'woolf.lab')), $text.Trim(), [System.Text.Encoding]::ASCII)
$env:MAMBA_ROOT_PREFIX = Join-Path (Get-Location) '.tools/mamba'
$env:MFA_ROOT_DIR = Join-Path (Get-Location) '.tools/mfa'
$mfa = '.tools/micromamba/micromamba.exe'
& $mfa run -p '.tools/aligner' python 'tools/run_mfa.py' align_one --config_path 'configs/woolf_mfa.yaml' (Join-Path $align 'woolf.wav') (Join-Path $align 'woolf.lab') english_us_arpa english_us_arpa (Join-Path $align 'woolf.TextGrid') --output_format long_textgrid --no_use_mp
if ($LASTEXITCODE -ne 0) { throw 'Alignment failed; inspect the audio and transcript.' }
Write-Host "Created $align/woolf.TextGrid"
