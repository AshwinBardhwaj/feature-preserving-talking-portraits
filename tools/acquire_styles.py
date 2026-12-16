"""Acquire public-domain paintings for the cross-style stroke study from Wikimedia Commons.

Follows tools/acquire_gallery.py and tools/acquire_gallery_previews.py: a generic
client user agent, Commons' own API metadata saved beside each file, and a hash of
what was downloaded. Files are Commons' published scaled renditions (at most WIDTH
pixels wide), large enough to resolve single strokes. Writes data/styles/CREDITS.txt.

Run from the project root:  .venv-animation/Scripts/python tools/acquire_styles.py
"""
import hashlib
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path("data/styles")
WIDTH = 3000
AGENT = {"User-Agent": "PortraitResearch/1.0 academic project"}
# key: (Commons file title, artist, title and date, collection, paint handling)
SOURCES = {
    "van_gogh_1887": ("File:Vincent van Gogh - Self-Portrait - Google Art Project (454045).jpg", "Vincent van Gogh",
                      "Self-Portrait, 1887", "Art Institute of Chicago, 1954.326", "short divisionist dabs"),
    "renoir_samary": ("File:Renoir - Portrait of Jeanne Samary (1877 Pushkin Museum).jpg", "Pierre-Auguste Renoir",
                      "Portrait of Jeanne Samary, 1877", "Pushkin Museum, Moscow", "loose, feathered impressionist strokes"),
    "modigliani_hebuterne": ("File:Jeanne Hébuterne (1898–1920) MET DT2180.jpg", "Amedeo Modigliani",
                             "Jeanne Hébuterne, 1919", "Metropolitan Museum of Art, 1956.184.2", "flat, outlined colour areas"),
    "sharaku_oniji": ("File:The actor Otani Oniji II as Yakko Edobei - Sharaku - TNM.jpg", "Tōshūsai Sharaku",
                      "The actor Ōtani Oniji as Yakko Edobei, 1794 (woodblock print)", "Tokyo National Museum", "flat printed colour, no brushwork"),
    "rembrandt_hires": ("File:Rembrandt van Rijn, Self-Portrait, 1659, NGA 79.jpg", "Rembrandt van Rijn",
                        "Self-Portrait, 1659", "National Gallery of Art, 1937.1.72", "late impasto over glazes"),
    "young_woman_hires": ("File:Study of a Young Woman MET DP353256.jpg", "Johannes Vermeer",
                          "Study of a Young Woman, c. 1665-67", "Metropolitan Museum of Art, 1979.396.1", "smooth blended paint"),
}


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=180)


def fetch(key, title):
    query = urllib.parse.urlencode(dict(action="query", format="json", titles=title, prop="imageinfo",
                                        iiprop="url|extmetadata|size|sha1", iiurlwidth=WIDTH))
    data = json.load(request("https://commons.wikimedia.org/w/api.php?" + query))
    info = next(iter(data["query"]["pages"].values()))["imageinfo"][0]
    (ROOT / f"{key}_source.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    path = ROOT / f"{key}.jpg"
    if not path.exists():
        with request(info["thumburl"]) as src, path.with_suffix(".jpg.part").open("wb") as dst:
            while block := src.read(1024 * 1024):
                dst.write(block)
        path.with_suffix(".jpg.part").rename(path)
    record = dict(url=info["thumburl"], path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  original_size=[info["width"], info["height"]], description_url=info["descriptionurl"],
                  licence=info["extmetadata"].get("LicenseShortName", {}).get("value"))
    (ROOT / f"{key}_download.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    credits = []
    for key, (title, artist, work, collection, handling) in SOURCES.items():
        try:
            record = fetch(key, title)
        except Exception as error:
            print(key, repr(error), flush=True)
            continue
        licence = re.sub(r"<[^>]+>", "", record["licence"] or "unknown")
        credits.append(f"{key}: {artist}, {work}; {collection}; {licence} (Wikimedia Commons)\n  {record['description_url']}\n"
                       f"  Paint handling: {handling}. Downloaded rendition: {record['url']}\n  sha256 {record['sha256']}\n")
        print(key, Path(record["path"]).stat().st_size, licence, flush=True)
    (ROOT / "CREDITS.txt").write_text(
        "Paintings for the cross-style stroke study. Faithful reproductions of public-domain two-dimensional works,\n"
        "downloaded from Wikimedia Commons by tools/acquire_styles.py. Images are cropped, resized, analysed and\n"
        "mesh-animated in this project.\n\n" + "\n".join(credits), encoding="utf-8")
