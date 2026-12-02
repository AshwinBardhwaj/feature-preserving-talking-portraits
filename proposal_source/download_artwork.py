"""Download the three documented reproductions; preserve source bytes."""
from pathlib import Path
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'proposal_package' / 'artwork'
ASSETS.mkdir(parents=True, exist_ok=True)
SOURCES = {
    'mona_lisa.jpg': 'https://upload.wikimedia.org/wikipedia/commons/6/6a/Mona_Lisa.jpg',
    'girl_pearl.jpg': 'https://www.mauritshuis.nl/media/wlola5to/0670_repro_2.jpg',
    'van_gogh.jpg': 'https://api.nga.gov/iiif/54ee6643-e0f9-4b92-a1d2-441e5108724d/full/full/0/default.jpg',
}

def download(item):
    name, url = item
    path = ASSETS / name
    if path.exists():
        return f'{name}: already downloaded ({path.stat().st_size:,} bytes)'
    request = urllib.request.Request(url, headers={'User-Agent': 'CS180AcademicProposal/1.0 (educational project; image attribution included)'})
    with urllib.request.urlopen(request, timeout=45) as response:
        data = response.read()
    path.write_bytes(data)
    return f'{name}: {len(data):,} bytes'

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(download, SOURCES.items()):
            print(result, flush=True)
