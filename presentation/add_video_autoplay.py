"""Give each embedded video in the deck PowerPoint's own playback timing.

pptxgenjs embeds the video file but writes no <p:timing>, so in a slide show
the video sits as a still poster until its hover controls are used. This adds
the markup PowerPoint itself writes for Playback > Start: Automatically, plus
the media node that makes the video clickable. Usage: python add_video_autoplay.py deck.pptx
"""
import re
import sys
import zipfile

DURATIONS_MS = {1: 6560, 10: 6500, 11: 6500, 12: 6520, 13: 40200, 14: 63470}  # by slide number
TIMING = (
    '<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
    '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
    '<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
    '<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
    '<p:par><p:cTn id="5" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
    '<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="6" dur="{dur}" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd>'
    '</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
    '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
    '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
    '<p:video><p:cMediaNode vol="80000"><p:cTn id="7" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn>'
    '<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cMediaNode></p:video>'
    '</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')

path = sys.argv[1]
with zipfile.ZipFile(path) as source:
    items = [(info, source.read(info.filename)) for info in source.infolist()]
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
    for info, data in items:
        match = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", info.filename)
        if match and b"<a:videoFile" in data:
            text = data.decode("utf-8")
            if "<p:timing>" in text:
                raise SystemExit(f"{info.filename} already has timing")
            pic = re.search(r'<p:pic>\s*<p:nvPicPr>\s*<p:cNvPr id="(\d+)"[^>]*>\s*<a:hlinkClick[^>]*ppaction://media', text)
            timing = TIMING.format(spid=pic.group(1), dur=DURATIONS_MS[int(match.group(1))])
            anchor = "</p:clrMapOvr>" if "</p:clrMapOvr>" in text else "</p:cSld>"
            assert text.count(anchor) == 1
            data = text.replace(anchor, anchor + timing).encode("utf-8")
            print("added autoplay to", info.filename, "shape", pic.group(1))
        out.writestr(info, data, compress_type=zipfile.ZIP_STORED if info.filename.endswith((".mp4", ".png")) else zipfile.ZIP_DEFLATED)
