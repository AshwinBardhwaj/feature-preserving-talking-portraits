"""Face and head control curves derived from the driving speech.

Every channel is a deterministic function of the audio samples, the phone
alignment (when one is trusted) and one integer seed. Nothing here is periodic:
the head nods on stressed syllables, drifts to a new small pose with each
phrase and eases back to rest in silence; blinks fall at pauses and phrase
boundaries with natural spacing in between; the eyes glance aside at phrase
boundaries and settle back; the brows follow pitch accents and stress.

These are authored rules about how speakers tend to move. They are not measured
from any speaker and not learned from data. All outputs are unit-free
(0..1 or -1..1); the renderer chooses the amplitude in pixels or degrees.
"""
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

REST_LABELS = {"", "sil", "sp", "spn", "<eps>", "<unk>"}
CHANNELS = ("loudness", "pitch_semitones", "voiced", "speaking", "emphasis", "head_roll", "head_dx", "head_dy",
            "brow", "blink", "gaze_x", "gaze_y")


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def loudness_envelope(audio, rate, times):
    """Loudness of the voice band, 0 (noise floor) to 1 (loud speech), at the frame times."""
    audio = np.asarray(audio, float)
    if audio.ndim == 2:
        audio = audio.mean(1)
    band = sosfiltfilt(butter(4, [150, min(3500, .45 * rate)], btype="band", fs=rate, output="sos"), audio)
    hop = max(rate // 100, 1)
    count = len(band) // hop
    rms = np.sqrt(np.mean(band[:count * hop].reshape(count, hop) ** 2, axis=1))
    rms = gaussian_filter1d(rms, 2.5)
    low, high = np.percentile(rms, 20), np.percentile(rms, 95)
    if high - low < 1e-9:
        return np.zeros(len(times))
    level = np.clip((rms - low) / (high - low), 0, 1) ** .8
    return np.interp(times, (np.arange(count) + .5) * hop / rate, level)


def pitch_track(audio, rate, times, low_hz=70., high_hz=400.):
    """Fundamental frequency by autocorrelation, in semitones about the speaker's median.

    Returns (semitones, voiced) at the frame times. Unvoiced stretches are filled by interpolation so
    the curve is continuous; ``voiced`` says where the estimate is real.
    """
    audio = np.asarray(audio, float)
    if audio.ndim == 2:
        audio = audio.mean(1)
    audio = sosfiltfilt(butter(2, [60, min(1000, .45 * rate)], btype="band", fs=rate, output="sos"), audio)
    window, hop = int(.04 * rate), max(rate // 100, 1)
    lag_low, lag_high = int(rate / high_hz), int(rate / low_hz)
    starts = np.arange(0, max(len(audio) - window, 1), hop)
    energy_floor = .08 * np.sqrt(np.mean(audio ** 2)) if len(audio) else 0.
    taper = np.hanning(window)
    f0 = np.full(len(starts), np.nan)
    for i, start in enumerate(starts):
        frame = audio[start:start + window]
        if len(frame) < window or np.sqrt(np.mean(frame ** 2)) < energy_floor:
            continue
        frame = (frame - frame.mean()) * taper
        spectrum = np.fft.rfft(frame, 2 * window)
        correlation = np.fft.irfft(spectrum * np.conj(spectrum))[:lag_high + 1]
        if correlation[0] <= 0:
            continue
        correlation = correlation / correlation[0]
        lag = lag_low + int(np.argmax(correlation[lag_low:lag_high + 1]))
        if correlation[lag] > .45:
            f0[i] = rate / lag
    centres = (starts + window / 2) / rate
    good = np.isfinite(f0)
    if good.sum() < 3:
        return np.zeros(len(times)), np.zeros(len(times), bool)
    semitones = 12 * np.log2(f0[good] / np.median(f0[good]))
    # Octave slips of the tracker would read as huge accents; keep the curve within an octave.
    semitones = np.clip(semitones, -12, 12)
    filled = np.interp(centres, centres[good], semitones)
    filled = gaussian_filter1d(filled, 4.)
    voiced = np.interp(times, centres, good.astype(float)) > .5
    return np.interp(times, centres, filled), voiced


def speech_pauses(phones, duration, min_pause=.18):
    """Silences of at least ``min_pause`` seconds from the alignment, including the lead-in and tail."""
    pauses = []
    for phone in phones:
        if phone["label"] in REST_LABELS:
            if pauses and abs(pauses[-1][1] - phone["start"]) < 1e-6:
                pauses[-1][1] = phone["end"]
            else:
                pauses.append([phone["start"], phone["end"]])
    return [(a, min(b, duration)) for a, b in pauses if b - a >= min_pause]


def envelope_pauses(loudness, times, min_pause=.25, threshold=.12):
    """Pauses read from the loudness envelope, for recordings whose alignment is not trusted."""
    quiet = loudness < threshold
    pauses, start = [], None
    step = times[1] - times[0]
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        if start is not None and (not q or i == len(quiet) - 1):
            end = i if not q else i + 1
            if (end - start) * step >= min_pause:
                pauses.append((times[start] - step / 2, times[end - 1] + step / 2))
            start = None
    return pauses


def stressed_syllables(phones, loudness, pitch, times):
    """Primary-stressed vowels from the alignment, each with a strength from its loudness and pitch."""
    events = []
    for phone in phones:
        if re.search(r"1$", phone["label"]):
            centre = (phone["start"] + phone["end"]) / 2
            events.append([centre, .6 * np.interp(centre, times, loudness) + .4 * np.clip(np.interp(centre, times, pitch) / 4, 0, 1)])
    return _normalise_strength(events)


def envelope_syllables(loudness, times):
    """Syllable peaks of the loudness envelope, for recordings whose alignment is not trusted."""
    step = times[1] - times[0]
    smooth = gaussian_filter1d(loudness, .04 / step)
    peaks, properties = find_peaks(smooth, prominence=.18, distance=max(int(.22 / step), 1))
    return _normalise_strength([[times[p], smooth[p] * (.5 + properties["prominences"][i])] for i, p in enumerate(peaks)])


def _normalise_strength(events):
    if not events:
        return []
    top = max(max(s for _, s in events), 1e-9)
    return [(float(t), float(np.clip(s / top, 0, 1))) for t, s in events]


def prominent_syllables(syllables, spacing=.7, floor=.5):
    """The syllables a speaker would mark with the head: the strongest ones, at least ``spacing`` seconds apart.

    A forced alignment marks a primary stress in almost every content word; nodding on all of them reads
    as bobbing. Syllables are taken strongest first and one is kept only if no kept one is within ``spacing``.
    """
    kept = []
    for time, strength in sorted(syllables, key=lambda e: -e[1]):
        if strength >= floor and all(abs(time - other) >= spacing for other, _ in kept):
            kept.append((time, strength))
    return sorted(kept)


def _kernel(times, centre, rise, fall):
    """A bump that eases up over ``rise`` seconds to its peak at ``centre`` and back down over ``fall``."""
    return np.where(times < centre, smoothstep(1 - (centre - times) / rise), smoothstep(1 - (times - centre) / fall))


def blink_times(pauses, speech_end, duration, rng, word_ends=()):
    """Blink onsets: most pauses draw one, and gaps between them are filled at natural intervals.

    Intervals between spontaneous blinks are log-normal (median about 3 s). A fill-in blink is moved to
    the nearest word end within 0.35 s when the alignment provides one, since blinks tend to fall at
    word and phrase boundaries rather than inside words.
    """
    candidates = []
    for start, end in pauses:
        if start <= 1e-6:        # lead-in silence: blink shortly before speaking starts
            if end > .5 and rng.random() < .6:
                candidates.append(end - rng.uniform(.25, .4))
        elif start < duration - .25 and rng.random() < .85:
            candidates.append(start + rng.uniform(.04, .14))
    word_ends = np.asarray(word_ends, float)
    onsets, clock, pending = [], 0., sorted(candidates)
    next_gap = lambda: float(np.clip(rng.lognormal(np.log(3.), .35), 1.5, 5.5))
    gap = next_gap()
    while True:
        due = clock + gap
        usable = [c for c in pending if c >= clock + .9 or not onsets]
        if usable and usable[0] <= due + .6:
            onset = usable[0]
        elif due < duration - .4:
            onset = due
            if len(word_ends):
                nearest = word_ends[np.argmin(np.abs(word_ends - due))]
                if abs(nearest - due) <= .35:
                    onset = float(nearest)
        else:
            break
        pending = [c for c in pending if c > onset]
        onsets.append(float(onset))
        clock, gap = onset, next_gap()
    return onsets


def blink_curve(times, onsets, rng):
    """Eyelid closure 0..1: lids close in about 90 ms and reopen more slowly, as real blinks do."""
    blink = np.zeros(len(times))
    for onset in onsets:
        depth = rng.uniform(.85, 1.)
        closing, hold, opening = rng.uniform(.08, .10), rng.uniform(.02, .04), rng.uniform(.17, .22)
        t = times - onset
        shape = np.where(t < closing, smoothstep(t / closing), np.where(t < closing + hold, 1., smoothstep(1 - (t - closing - hold) / opening)))
        blink = np.maximum(blink, depth * np.where(t < 0, 0., shape))
    return blink


def gaze_curves(times, pauses, speech_start, speech_end, rng):
    """Small glances at phrase boundaries: a quick move aside, a short hold, and a return to centre."""
    gaze = np.zeros((len(times), 2))
    side = rng.choice([-1., 1.])
    events = []
    for start, end in pauses:
        if start <= speech_start or start >= speech_end - .2 or rng.random() > .7:
            continue
        side = -side if rng.random() < .7 else side
        target = np.array([side * rng.uniform(.6, 1.), rng.uniform(-.15, .45)])
        leave = start + rng.uniform(0., .08)
        back = max(end + rng.uniform(.05, .3), leave + rng.uniform(.35, .7))
        events.append(dict(leave=float(leave), back=float(back), target=target.tolist()))
        # Saccades are fast (about 60 ms); the return is slightly slower so the eyes appear to settle.
        weight = smoothstep((times - leave) / .06) * (1 - smoothstep((times - back) / .10))
        gaze = np.where(np.abs(weight[:, None] * target) > np.abs(gaze), weight[:, None] * target, gaze)
    return gaze, events


def motion_controls(audio, rate, fps, phones=None, words=None, duration=None, seed=0, speech_end=None):
    """All control curves for one clip, sampled at frame centres.

    ``phones``/``words`` are the forced alignment (dicts with start, end, label). Pass ``phones=None``
    when the alignment is not trusted: pauses and syllables are then read from the loudness envelope.
    Returns a dict with one array per name in ``CHANNELS`` plus ``time_seconds``, and ``events`` (pauses,
    stressed syllables, blink onsets, glances, phrase poses) for figures and review.
    """
    audio = np.asarray(audio, float)
    duration = len(audio) / rate if duration is None else float(duration)
    count = int(np.ceil(duration * fps - 1e-9))
    times = (np.arange(count) + .5) / fps
    rng = np.random.default_rng(seed)
    loudness = loudness_envelope(audio, rate, times)
    pitch, voiced = pitch_track(audio, rate, times)
    if speech_end is not None:
        loudness = loudness * (times < speech_end)
    if phones is not None:
        pauses = speech_pauses(phones, duration)
        syllables = stressed_syllables(phones, loudness, pitch, times)
        word_ends = [w["end"] for w in (words or []) if w["label"] not in REST_LABELS]
    else:
        pauses = envelope_pauses(loudness, times)
        syllables = envelope_syllables(loudness, times)
        word_ends = []
    if speech_end is not None:
        pauses = [(a, b) for a, b in pauses if a < speech_end] + [(speech_end, duration)]
        syllables = [(t, s) for t, s in syllables if t < speech_end]
    speech_start = pauses[0][1] if pauses and pauses[0][0] <= 1e-6 else 0.
    last_sound = pauses[-1][0] if pauses and pauses[-1][1] >= duration - 1e-6 else duration
    # 1 while a phrase is being spoken, easing to 0 across pauses and the silent ends.
    speaking = np.ones(count)
    for start, end in pauses:
        speaking[(times >= start) & (times < end)] = 0.
    speaking = gaussian_filter1d(speaking, .12 * fps, mode="nearest")

    # Stress: a bump per stressed syllable. The head starts down slightly before the vowel and recovers after it.
    accents = prominent_syllables(syllables)
    emphasis = np.zeros(count)
    for centre, strength in accents:
        emphasis = np.maximum(emphasis, strength * _kernel(times, centre, .16, .42))
    emphasis = gaussian_filter1d(emphasis, .03 * fps, mode="nearest")

    # Phrase poses: with each new phrase the head settles into a new small pose; in silence it returns to rest.
    boundaries = [speech_start] + [end for start, end in pauses if speech_start < start < last_sound] + [last_sound]
    pose = np.zeros((count, 3))
    sign, phrase_poses = rng.choice([-1., 1.]), []
    for begin, finish in zip(boundaries[:-1], boundaries[1:]):
        sign = -sign
        target = np.array([sign * rng.uniform(.45, 1.), sign * rng.uniform(.2, .9) * rng.choice([-1., 1.], p=[.3, .7]), rng.uniform(-.6, .6)])
        inside = (times >= begin - .12) & (times < finish)
        pose[inside] = target
        phrase_poses.append(dict(start=float(begin), end=float(finish), roll=float(target[0]), dx=float(target[1]), dy=float(target[2])))
    for start, end in pauses:   # between phrases the pose relaxes most of the way; in long silences fully
        inside = (times >= start) & (times < end)
        pose[inside] *= .0 if (end - start > .8 or start <= 1e-6 or end >= duration - 1e-6) else .35
    pose = gaussian_filter1d(pose, .28 * fps, axis=0, mode="constant")
    # Louder passages lift the head a little; this follows the slow loudness contour, not single syllables.
    slow = gaussian_filter1d(loudness, .35 * fps, mode="nearest") - gaussian_filter1d(loudness, 1.6 * fps, mode="nearest")
    nod_side = np.interp(times, [p["start"] for p in phrase_poses] or [0.], [np.sign(p["roll"]) for p in phrase_poses] or [1.])
    head_roll = .62 * pose[:, 0] + .30 * nod_side * emphasis
    head_dx = .7 * pose[:, 1]
    head_dy = .35 * pose[:, 2] + .75 * emphasis - .5 * np.clip(slow, -.5, .5)
    # Soft limit, so curves stay within -1..1 without a visible clamp, and exact rest at both ends of the clip.
    ends = smoothstep(times / .3) * smoothstep((duration - times) / .3)
    limit = lambda v: np.tanh(v) * ends

    # Brows: rise with pitch accents (pitch above its local level while voiced) and with stressed syllables.
    local = pitch - gaussian_filter1d(pitch, .9 * fps, mode="nearest")
    accent = np.clip(local / 3., 0, 1) * voiced * smoothstep(loudness / .3)
    stress_slow = np.zeros(count)
    for centre, strength in accents:
        stress_slow = np.maximum(stress_slow, strength * _kernel(times, centre, .18, .65))
    brow = np.clip(gaussian_filter1d(.65 * accent + .55 * stress_slow, .07 * fps, mode="nearest"), 0, 1)

    onsets = blink_times(pauses, last_sound, duration, rng, word_ends)
    blink = blink_curve(times, onsets, rng)
    gaze, glances = gaze_curves(times, pauses, speech_start, last_sound, rng)
    # A glance usually comes with a blink; when a glance has none nearby, the eyes still move without one.
    curves = dict(time_seconds=times, loudness=loudness, pitch_semitones=pitch, voiced=voiced.astype(float), speaking=speaking,
                  emphasis=emphasis, head_roll=limit(head_roll), head_dx=limit(head_dx), head_dy=limit(head_dy),
                  brow=brow, blink=blink, gaze_x=gaze[:, 0], gaze_y=gaze[:, 1])
    curves["events"] = dict(seed=int(seed), pauses=[[float(a), float(b)] for a, b in pauses],
                            stressed_syllables=[[t, s] for t, s in syllables], head_accents=[[t, s] for t, s in accents], blink_onsets=onsets, glances=glances,
                            phrase_poses=phrase_poses, speech_start=float(speech_start), speech_end=float(last_sound),
                            source="alignment" if phones is not None else "loudness envelope")
    return curves


def follow_mouth(opening, widening, fps):
    """Cheek and jaw cues from the mouth itself: soft tissue follows the lips a few tens of milliseconds late.

    ``opening`` and ``widening`` are per-frame lip opening and lip widening, each scaled 0..1. Returns
    (jaw, cheek): jaw drop follows opening; the cheeks lift with widening and are drawn down by a wide-open jaw.
    """
    lag = max(int(round(.03 * fps)), 0)
    delayed = lambda v: gaussian_filter1d(np.concatenate([np.repeat(v[:1], lag), v[:len(v) - lag]]) if lag else v, .04 * fps, mode="nearest")
    jaw = delayed(np.clip(opening, 0, 1))
    cheek = delayed(np.clip(widening, 0, 1)) - .5 * jaw
    return jaw, cheek


def save_controls(path_stem, curves):
    """Write the per-frame curves as CSV and the events as JSON next to it."""
    import csv
    import json
    from pathlib import Path
    stem = Path(path_stem)
    names = ["time_seconds", *CHANNELS] + [k for k in curves if k not in CHANNELS and k not in ("time_seconds", "events")]
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(names)
        for i in range(len(curves["time_seconds"])):
            writer.writerow([f"{float(curves[name][i]):.6f}" for name in names])
    stem.with_name(stem.name + "_events.json").write_text(json.dumps(curves["events"], indent=2), encoding="utf-8")
