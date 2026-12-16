"""Report on the Woolf forced alignment: coverage, unaligned words, and agreement with the recogniser's word timings.

Run from the project root:
  PYTHONPATH=src .venv-animation/Scripts/python tools/check_woolf_alignment.py
"""
import json
import re
from pathlib import Path

import numpy as np

from portraits.align import pose_for_phone, read_textgrid

ROOT = Path("runs/woolf_1937")
EXCERPT_START = 197.0
DURATION = 40.2


def main():
    tiers = read_textgrid(ROOT / "alignment/woolf.TextGrid")
    words = [w for w in next(v for k, v in tiers.items() if k.endswith("words")) if w["label"] not in {"", "<eps>"}]
    phones = [p for p in next(v for k, v in tiers.items() if k.endswith("phones")) if p["label"] not in {"", "sil", "sp", "<eps>"}]
    transcript = (ROOT / "alignment/woolf.lab").read_text(encoding="utf-8-sig").split()
    unaligned = [w for w in words if w["label"] in {"<unk>", "spn"}]
    unknown_phones = [p for p in phones if p["label"] in {"spn", "<unk>"}]
    for p in phones:
        if p["label"] not in {"spn", "<unk>"}:
            pose_for_phone(p["label"])   # raises if a phone has no viseme

    # The recogniser's word timings on the whole recording, as an independent check on word starts.
    asr = json.loads((ROOT / "asr/whisper_full_recording.json").read_text())
    heard = [(w["start"] - EXCERPT_START, re.sub(r"[^a-z]", "", w["word"].lower())) for s in asr["segments"] for w in s["words"]
             if EXCERPT_START <= w["start"] < EXCERPT_START + DURATION]
    differences, cursor = [], 0
    for word in words:
        for index in range(cursor, len(heard)):
            if heard[index][1] == word["label"] and abs(heard[index][0] - word["start"]) < 1.5:
                differences.append(heard[index][0] - word["start"]); cursor = index + 1
                break
    differences = np.array(differences)
    lengths = np.array([p["end"] - p["start"] for p in phones])
    report = dict(
        transcript_words=len(transcript), aligned_words=len(words) - len(unaligned),
        words_in_order=[w["label"] for w in words] == transcript,
        unaligned_words=[w["label"] for w in unaligned], unknown_phone_intervals=len(unknown_phones),
        phones=len(phones), words_in_dictionary_order_note="words_in_order compares the aligned word tier with the .lab", first_word_start=words[0]["start"], last_word_end=words[-1]["end"],
        speech_seconds=float(sum(w["end"] - w["start"] for w in words)), excerpt_seconds=DURATION,
        phone_seconds_min=float(lengths.min()), phone_seconds_median=float(np.median(lengths)), phone_seconds_max=float(lengths.max()),
        phones_at_minimum_30ms=int(np.sum(lengths <= .0301)), phones_longer_than_400ms=[(p["label"], round(p["start"], 2), round(p["end"], 2)) for p in phones if p["end"] - p["start"] > .4],
        bilabials=[(p["label"], round(p["start"], 2), round(p["end"], 2)) for p in phones if p["label"] in {"B", "P", "M"}],
        recogniser_check=dict(words_matched=len(differences), median_abs_start_difference_seconds=float(np.median(np.abs(differences))),
                              p90_abs_start_difference_seconds=float(np.percentile(np.abs(differences), 90)),
                              max_abs_start_difference_seconds=float(np.abs(differences).max()),
                              note="faster-whisper base.en word starts minus MFA word starts; the recogniser's word timings are themselves approximate"),
        words=[dict(word=w["label"], start=round(w["start"], 3), end=round(w["end"], 3)) for w in words])
    (ROOT / "alignment/alignment_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "words"}, indent=1))
    print(" ".join(f"{w['label']}@{w['start']:.2f}" for w in words))


if __name__ == "__main__":
    main()
