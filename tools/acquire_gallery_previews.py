"""Use Commons' published thumbnail/transcode sizes when originals are throttled."""
import json,hashlib,urllib.parse,urllib.request
from pathlib import Path
from acquire_gallery import ROOT,SOURCES

def request(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'PortraitResearch/1.0 academic project'}),timeout=120)

for key,title in SOURCES.items():
    try:
        video=key.endswith('_speech')
        query=dict(action='query',format='json',titles=title,prop='videoinfo' if video else 'imageinfo')
        query.update(dict(viprop='url|derivatives') if video else dict(iiprop='url',iiurlwidth=960))
        data=json.load(request('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(query)))
        info=next(iter(data['query']['pages'].values()))['videoinfo' if video else 'imageinfo'][0]
        if video:
            options=[r for r in info['derivatives'] if 360<=r.get('height',0)<=720]
            options.sort(key=lambda r:(abs(r['height']-480),r['bandwidth']))
            url=options[0]['src'];suffix=Path(url).suffix
        else:url=info['thumburl'];suffix='.jpg'
        path=ROOT/(key+suffix)
        if not path.exists():
            with request(url) as src,path.with_suffix(suffix+'.part').open('wb') as dst:
                while block:=src.read(1024*1024):dst.write(block)
            path.with_suffix(suffix+'.part').rename(path)
        (ROOT/(key+'_download.json')).write_text(json.dumps(dict(url=url,path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),metadata=data),indent=2))
        print(key,path.stat().st_size,'downloaded',flush=True)
    except Exception as error:print(key,repr(error),flush=True)
