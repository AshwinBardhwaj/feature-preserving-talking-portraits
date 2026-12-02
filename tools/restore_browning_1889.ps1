$ErrorActionPreference = 'Stop'
$root = 'runs/browning_1889'
$ffmpeg = '.tools/aligner/Library/bin/ffmpeg.exe'
if (-not (Test-Path -LiteralPath (Join-Path $root 'browning_original.mp3'))) {
    throw 'Run tools/prepare_browning_1889.py first.'
}
& $ffmpeg -v error -nostdin -y -i (Join-Path $root 'browning_original.mp3') -vn -ac 1 -ar 16000 -af 'highpass=f=120,lowpass=f=4800,afftdn=nr=14:nf=-45:tn=1,loudnorm=I=-20:TP=-2:LRA=7' -c:a pcm_s16le (Join-Path $root 'browning_restored.wav')
if ($LASTEXITCODE -ne 0) { throw 'Audio restoration failed.' }
& $ffmpeg -v error -nostdin -y -i (Join-Path $root 'browning_restored.wav') -c:a libmp3lame -b:a 128k (Join-Path $root 'browning_restored.mp3')
if ($LASTEXITCODE -ne 0) { throw 'Could not encode the denoised listening copy.' }
Write-Host 'Original cylinder retained; filtered listening/rendering copies created. No synthetic speech was added.'
