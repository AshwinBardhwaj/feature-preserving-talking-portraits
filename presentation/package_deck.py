"""Zip the deck with the videos and figures it uses. Run from the project root after the deck is built:
  python presentation/package_deck.py
Writes talking_portraits_package.zip in the project root.
"""
import hashlib
import re
import zipfile
from pathlib import Path

ASSETS = Path("presentation/assets")
OUT = Path("talking_portraits_package.zip")
STYLES = ("van_gogh_1887", "renoir_samary", "rembrandt", "modigliani_hebuterne", "mona_lisa", "sharaku_oniji")
EXTRA = {
    "figures/three_model_comparison_hallo2.png": "runs/feature_preserving_review/triptych_hallo2/three_model_comparison.png",
    "videos/three_model_full_with_metrics.mp4": "runs/feature_preserving_review/triptych_hallo2/brushstroke_triptych_three_model.mp4",
    "videos/hallo2_vermeer_full_frame.mp4": "runs/hallo2-modal-v1/hallo2_vermeer_seed42.mp4",
    "figures/woolf_mouth_comparison.png": "runs/woolf_1937/speaking-003/mouth_comparison_001_002_003.png",
}
README = """Talking Portraits That Keep Their Brushwork - presentation package

talking_portraits.pptx   14 slides; videos are embedded and set to play automatically.
videos/                  the clips embedded in the deck, plus:
                           three_model_full_with_metrics.mp4  comparison video with its metrics table
                           hallo2_vermeer_full_frame.mp4      Hallo2 output before cropping to the figure framing
figures/                 the still images used on the slides, plus:
                           three_model_comparison_hallo2.png  publication-style comparison figure
                           woolf_mouth_comparison.png         Woolf mouth close-ups across the three renders

Slide videos: short_head (slide 1), styles_montage (10, silent), renoir_speaking (11),
three_model_panels (12), woolf_speaking (13), long_head (14). cover_*.png are the videos' poster frames.
"""

script = Path("presentation/build_deck.js").read_text(encoding="utf-8")
used = set(re.findall(r'A\("([^"]+)"\)', script)) | set(re.findall(r'b64\("([^"]+)"\)', script))
used |= {f"pose_{name}.png" for name in ("closed", "open", "wide", "rounded", "labiodental")}
for key in STYLES:
    used |= {f"style_{key}_view.png", f"style_{key}_units.png"}
missing = sorted(name for name in used if not (ASSETS / name).exists())
if missing:
    raise SystemExit(f"missing assets: {missing}")

store = lambda name: zipfile.ZIP_STORED if name.endswith((".mp4", ".pptx")) else zipfile.ZIP_DEFLATED
with zipfile.ZipFile(OUT, "w") as package:
    package.write("presentation/talking_portraits.pptx", "talking_portraits.pptx", zipfile.ZIP_STORED)
    package.writestr("README.txt", README, zipfile.ZIP_DEFLATED)
    for name in sorted(used):
        package.write(ASSETS / name, ("videos/" if name.endswith(".mp4") else "figures/") + name, store(name))
    for arc, source in EXTRA.items():
        package.write(source, arc, store(arc))
with zipfile.ZipFile(OUT) as package:
    if package.testzip() is not None:
        raise SystemExit("zip failed its integrity check")
    names = package.namelist()
print(len(names), "entries;", sum(n.endswith(".mp4") for n in names), "videos;", round(OUT.stat().st_size / 1e6, 1), "MB")
print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())
