"""Prepare a licensed LibriSpeech utterance without trimming or resampling."""
from pathlib import Path
import json
import tarfile
import urllib.request
import zipfile
import numpy as np
import soundfile as sf
from .io import digest,save_json


def main():
    base=Path("data/audio")
    source=base/"source_librispeech"
    source.mkdir(parents=True,exist_ok=True)
    utterance="6930-75918-0017"
    url="https://www.openslr.org/resources/12/test-clean.tar.gz"
    required=[utterance+".flac","6930-75918.trans.txt","LICENSE.TXT","SPEAKERS.TXT","CHAPTERS.TXT","README.TXT"]
    if not all((source/name).exists() for name in required):
        # Stream the archive; write only explicitly requested basenames, never extract paths.
        with urllib.request.urlopen(url,timeout=60) as response:
            with tarfile.open(fileobj=response,mode="r|gz") as archive:
                for member in archive:
                    name=Path(member.name).name
                    if member.isfile() and name in required:
                        content=archive.extractfile(member).read()
                        destination=source/name
                        if destination.exists() and destination.read_bytes()!=content:
                            raise ValueError("Refusing to replace differing source file: "+name)
                        destination.write_bytes(content)
                    if all((source/name).exists() for name in required): break
    transcripts=dict(line.split(" ",1) for line in (source/"6930-75918.trans.txt").read_text().splitlines())
    transcript=transcripts[utterance]
    pcm,sr=sf.read(source/(utterance+".flac"),dtype="int16")
    if pcm.ndim!=1 or sr!=16000: raise ValueError("Expected mono 16 kHz source; no relabeling allowed")
    clipped=int(np.sum((pcm==-32768)|(pcm==32767)))
    if clipped: raise ValueError("Source has full-scale samples")
    duration=len(pcm)/sr
    if not 6<=duration<=10: raise ValueError("Duration outside acquisition range")
    corpus=base/"corpus"; corpus.mkdir(exist_ok=True)
    audio=corpus/"clip01.wav"
    if audio.exists():
        existing,existing_sr=sf.read(audio,dtype="int16")
        if existing_sr!=sr or not np.array_equal(existing,pcm):
            raise ValueError("Refusing to replace differing clip01.wav")
    else:
        sf.write(audio,pcm,sr,subtype="PCM_16")
    lab=corpus/"clip01.lab"
    if lab.exists() and lab.read_text().strip()!=transcript:
        raise ValueError("Refusing to replace differing transcript")
    lab.write_text(transcript+"\n",encoding="utf-8")
    decoded,rate=sf.read(audio,dtype="int16")
    assert rate==sr and np.array_equal(decoded,pcm)
    signal=pcm.astype(float)/32768
    frame_length=320
    energy=np.sqrt(np.mean(signal[:len(signal)//frame_length*frame_length].reshape(-1,frame_length)**2,axis=1))
    # Low-energy frames are an acoustic diagnostic, not claimed phone/silence labels.
    metadata=dict(id="clip01",date_acquired="2026-11-15",dataset="LibriSpeech test-clean",utterance_id=utterance,
        source_url=url,dataset_page="https://www.openslr.org/12",
        source_archive_member="LibriSpeech/test-clean/6930/75918/"+utterance+".flac",
        book="Ten Years Later",author="Alexandre Dumas",chapter="11 - Night",reader="Nolan Fout",
        book_page="https://librivox.org/ten-years-later-by-alexandre-dumas/",
        license="CC BY 4.0",license_url="https://creativecommons.org/licenses/by/4.0/",
        reuse_basis="Published dataset license; replaces planned team-member recording. No private speaker consent record claimed.",
        attribution="LibriSpeech (c) 2014 Vassil Panayotov; prepared with assistance of Daniel Povey. Original LibriVox reading by Nolan Fout of Ten Years Later by Alexandre Dumas.",
        source_sha256=digest(source/(utterance+".flac")),wav_sha256=digest(audio),transcript_sha256=digest(lab),
        transcript=transcript,transcript_provenance="Exact supplied LibriSpeech utterance transcript; no ASR-generated transcription",
        sample_rate=sr,channels=1,samples=len(pcm),duration_seconds=duration,
        original_capture_rate="Not established; source corpus FLAC is 16 kHz",
        start_offset_in_source_utterance_seconds=0,end_offset_in_source_utterance_seconds=duration,
        chapter_time_offset_seconds=None,processing="Lossless FLAC decode to mono PCM16 WAV; no trim, gain change, resampling, or padding",
        qa=dict(clipped_sample_count=clipped,peak_absolute=float(abs(signal).max()),
                peak_dbfs=float(20*np.log10(abs(signal).max())),rms_dbfs=float(20*np.log10(np.sqrt(np.mean(signal**2)))),
                low_energy_20ms_frames=int(np.sum(energy<.01)),total_20ms_frames=len(energy),pcm_roundtrip_exact=True,
                listening_review="PENDING: no claim of an auditory review",human_transcript_audit="PENDING",
                phone_alignment="NOT_RUN",timing_accuracy="NOT_MEASURED"),
        selection_reason="6-10 seconds, clean subset, no full-scale samples, complete supplied sentence, /b,p/ and /f,v/ opportunities with varied vowels; selected before animation comparisons")
    save_json(base/"clip01_manifest.json",metadata)
    credits="""SPEECH SOURCE AND REUSE
LibriSpeech test-clean utterance 6930-75918-0017, downloaded November 15, 2026.
Dataset: https://www.openslr.org/12
Archive: https://www.openslr.org/resources/12/test-clean.tar.gz
License: Creative Commons Attribution 4.0 International (CC BY 4.0)
https://creativecommons.org/licenses/by/4.0/

Credit: LibriSpeech (c) 2014 Vassil Panayotov; prepared with assistance of
Daniel Povey. Original LibriVox reading by Nolan Fout of Ten Years Later by
Alexandre Dumas, chapter 11 (Night).
https://librivox.org/ten-years-later-by-alexandre-dumas/

Modification: source FLAC decoded losslessly to mono 16 kHz PCM16 WAV.
No trimming, gain change, padding or resampling. Preserve credit and license
with redistributed audio and add attribution to the presentation/report.
This published licensed recording replaces the planned private team recording;
no individual consent form was collected or is asserted.

Transcript supplied by LibriSpeech; listening audit and alignment remain pending.
No claim of speaker endorsement of the portrait animation.
"""
    (base/"CREDITS.txt").write_text(credits,encoding="utf-8")
    archive=Path("m2-speech-clip01.zip")
    if archive.exists(): raise FileExistsError("Preserving existing review archive")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for path in [audio,lab,base/"clip01_manifest.json",base/"CREDITS.txt",source/"LICENSE.TXT"]:
            z.write(path,path.name)
        z.writestr("transcript.txt",transcript+"\n")
    with zipfile.ZipFile(archive) as z: assert z.testzip() is None
    print(json.dumps(dict(duration=duration,transcript=transcript,qa=metadata["qa"],archive=str(archive.resolve()),bytes=archive.stat().st_size),indent=2))


if __name__=="__main__": main()
