"""Stronger noise cleanup for the 1889 Browning cylinder.

The earlier restore (tools/restore_browning_1889.ps1) used one FFmpeg afftdn
pass and left most of the surface hiss. This keeps the same recording and
timing, and removes more noise in three steps:
  1. FFmpeg: declick, then band-limit to the range a wax cylinder carries.
  2. Spectral gating: the noise level is tracked per frequency over a few
     seconds, and time-frequency regions near that level are turned down.
  3. FFmpeg: loudness normalisation.
Nothing is synthesised. Sample count and timing match the earlier restore, so
the existing forced alignment still applies.

Run from the project root:
  .venv-animation/Scripts/python tools/clean_browning_audio.py
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter, percentile_filter, uniform_filter
from scipy.signal import istft, stft

ROOT = Path("runs/browning_1889")
FFMPEG = Path(".tools/aligner/Library/bin/ffmpeg.exe").resolve()
RATE = 16000
MAX_CUT_DB = 20.     # most a noise-only bin is turned down; a floor keeps the result from sounding hollow
OVERSUBTRACT = 2.5   # how far above the tracked noise level a neighbourhood must rise before it is kept


def ffmpeg(*args):
    subprocess.run([str(FFMPEG), "-v", "error", "-nostdin", "-y", *map(str, args)], check=True)


def spectral_gate(audio):
    _, _, spectrum = stft(audio, RATE, nperseg=512, noverlap=384)
    power = np.abs(spectrum) ** 2
    # Noise level per frequency: the median over about 3 s, so it follows the cylinder's slow drift.
    # Speech is sparse in time and frequency, so the median is the crackle and hiss, not the voice.
    frames_per_second = RATE / 128
    noise = 1.44 * percentile_filter(power, 50, size=(1, int(3 * frames_per_second)), mode="nearest")
    # Judge each bin from its neighbourhood (3 bins x 56 ms): single crackle spikes no longer pass as speech.
    local = uniform_filter(power, size=(3, 7), mode="nearest")
    gain = np.sqrt(np.maximum(1 - OVERSUBTRACT * noise / np.maximum(local, 1e-20), 0))
    gain = median_filter(gain, size=(3, 3), mode="nearest")  # removes isolated surviving bins ("musical noise")
    gain = np.maximum(uniform_filter(gain, size=(3, 3), mode="nearest"), 10 ** (-MAX_CUT_DB / 20))
    _, cleaned = istft(spectrum * gain, RATE, nperseg=512, noverlap=384)
    return cleaned[:len(audio)]


def level_db(audio, mask):
    return float(10 * np.log10(np.mean(audio[mask] ** 2) + 1e-20))


def main():
    work = ROOT / "clean_work"
    work.mkdir(exist_ok=True)
    ffmpeg("-i", ROOT / "browning_original.mp3", "-vn", "-ac", "1", "-ar", RATE,
           "-af", "adeclick=w=40:o=75,highpass=f=140:p=2,lowpass=f=3800:p=2", "-c:a", "pcm_f32le", work / "band_limited.wav")
    audio, _ = sf.read(work / "band_limited.wav")
    sf.write(work / "gated.wav", spectral_gate(audio), RATE, subtype="FLOAT")
    ffmpeg("-i", work / "gated.wav", "-af", "loudnorm=I=-19:TP=-2:LRA=9", "-ar", RATE, "-c:a", "pcm_s16le", ROOT / "browning_clean.wav")
    ffmpeg("-i", ROOT / "browning_clean.wav", "-c:a", "libmp3lame", "-b:a", "128k", ROOT / "browning_clean.mp3")

    # Speech-to-noise level, measured the same way on each version: aligned speech against aligned pauses.
    from portraits.align import read_textgrid
    speech = np.zeros(int(34 * RATE), bool); pause = np.zeros_like(speech)
    for name, offset in (("poem", 0.), ("apology", 15.)):
        tiers = read_textgrid(ROOT / "alignment-denoised" / f"{name}.TextGrid")
        for interval in next(v for k, v in tiers.items() if k.endswith("phones")):
            a, b = (int((t + offset) * RATE) for t in (interval["start"], interval["end"]))
            if interval["label"] in ("", "sil", "sp") and b - a > .15 * RATE:
                pause[a + 800:b - 800] = True
            elif interval["label"] not in ("", "sil", "sp", "spn"):
                speech[a:b] = True
    report = {}
    for label, path in (("band_limited_only", work / "band_limited.wav"), ("earlier_restore", ROOT / "browning_restored.wav"), ("new_clean", ROOT / "browning_clean.wav")):
        track, _ = sf.read(path)
        track = track[:len(speech)]
        report[label] = {"speech_db": level_db(track, speech[:len(track)]), "pause_db": level_db(track, pause[:len(track)])}
        report[label]["speech_minus_pause_db"] = report[label]["speech_db"] - report[label]["pause_db"]
    report["pause_seconds_measured"] = float(pause.sum() / RATE)
    report["samples"] = {"earlier_restore": sf.info(ROOT / "browning_restored.wav").frames, "new_clean": sf.info(ROOT / "browning_clean.wav").frames}
    (ROOT / "browning_clean_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
