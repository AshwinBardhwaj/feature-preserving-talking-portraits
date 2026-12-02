# Run from the project root after installing .tools/aligner with micromamba.
$ErrorActionPreference = 'Stop'
$env:MAMBA_ROOT_PREFIX = Join-Path (Get-Location) '.tools/mamba'
$env:MFA_ROOT_DIR = Join-Path (Get-Location) '.tools/mfa'
$alignOutput = 'data/audio/mfa_raw/clip01.TextGrid'
if (Test-Path -LiteralPath $alignOutput) {
    throw 'Raw alignment exists and is preserved. Choose a new output path to rerun.'
}
New-Item -ItemType Directory -Force 'data/audio/mfa_raw' | Out-Null
& '.tools/micromamba/micromamba.exe' run -p '.tools/aligner' python 'tools/run_mfa.py' align_one 'data/audio/corpus/clip01.wav' 'data/audio/corpus/clip01.lab' english_us_arpa english_us_arpa $alignOutput --output_format long_textgrid --no_use_mp
if ($LASTEXITCODE -ne 0) { throw 'MFA alignment failed; inspect its diagnostics.' }
