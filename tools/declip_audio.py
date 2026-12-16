"""Repair clipped peaks in a recording and lower its level.

Samples at the clipping ceiling are treated as missing and rebuilt from the surrounding waveform with an
autoregressive model (Janssen, Veldhuis & Vries 1986): the model is fitted to the neighbourhood and the
missing samples are chosen to minimise its prediction error, a few rounds. Rebuilt samples are a plausible
estimate of the lost peaks, not the original signal. Timing is unchanged, so alignments still apply.

  .venv-animation/Scripts/python tools/declip_audio.py in.wav out.wav [target_rms_db]
"""
import sys

import numpy as np
import soundfile as sf

ORDER, CONTEXT, ROUNDS = 32, 640, 6


def ar_coefficients(x, order):
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    r[0] *= 1.0001
    matrix = np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)])
    return np.r_[1., -np.linalg.solve(matrix, r[1:order + 1])]          # prediction-error filter


def declip(audio, ceiling=.98):
    x = audio.astype(float).copy()
    missing = np.abs(x) >= ceiling * np.abs(x).max()
    index = np.flatnonzero(missing)
    groups = np.split(index, np.flatnonzero(np.diff(index) > CONTEXT // 2) + 1) if len(index) else []
    for group in groups:
        lo, hi = max(group[0] - CONTEXT, 0), min(group[-1] + CONTEXT + 1, len(x))
        seg, gap = x[lo:hi].copy(), np.flatnonzero(missing[lo:hi])
        known = np.setdiff1d(np.arange(len(seg)), gap)
        # Side of the peak, from the neighbourhood: a lone full-scale sample of the opposite sign inside a
        # peak is an overflow of the recorder, not signal.
        padded = np.pad(seg, 3, mode="edge")
        sign = np.sign(np.median(np.stack([padded[k:k + len(seg)] for k in range(7)]), axis=0)[gap])
        floor = np.where(sign == np.sign(seg[gap]), np.abs(seg[gap]), 0.)
        for _ in range(ROUNDS):
            a = ar_coefficients(seg, ORDER)
            rows = len(seg) - ORDER
            filt = np.zeros((rows, len(seg)))
            for k in range(ORDER + 1):
                filt[np.arange(rows), np.arange(rows) + ORDER - k] = a[k]
            solution = np.linalg.lstsq(filt[:, gap], -filt[:, known] @ seg[known], rcond=None)[0]
            # A clipped sample was at least as large as the ceiling, on the same side.
            seg[gap] = sign * np.maximum(sign * solution, floor)
        x[lo:hi][gap] = seg[gap]
    return x, int(missing.sum()), len(groups)


if __name__ == "__main__":
    audio, rate = sf.read(sys.argv[1])
    fixed, count, groups = declip(audio)
    target = float(sys.argv[3]) if len(sys.argv) > 3 else -24.
    gain = 10 ** (target / 20) / np.sqrt((fixed ** 2).mean())
    gain = min(gain, .89 / np.abs(fixed).max())                          # never above -1 dBFS
    sf.write(sys.argv[2], fixed * gain, rate, subtype="PCM_16")
    print(f"rebuilt {count} clipped samples in {groups} places; peak before rebuild 1.0 -> {np.abs(fixed).max():.2f} of old full scale; "
          f"gain {20 * np.log10(gain):.1f} dB; output peak {np.abs(fixed * gain).max():.3f}, rms {20 * np.log10(np.sqrt(((fixed * gain) ** 2).mean())):.1f} dB")
