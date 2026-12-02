"""Acquire public sources with original Wikimedia metadata and hashes."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import urllib.parse
import urllib.request

ROOT=Path('data/gallery')
SOURCES={
 'rembrandt':'File:Rembrandt van Rijn, Self-Portrait, 1659, NGA 79.jpg',
 'young_woman':'File:Study of a Young Woman MET DP353256.jpg',
 'jfk':'File:John F. Kennedy, White House color photo portrait.jpg',
 'fdr':'File:FDR 1944 Color Portrait.jpg',
 'obama':'File:Official portrait of Barack Obama.jpg',
 'jfk_speech':'File:John F. Kennedy Inauguration Speech.ogv',
 'fdr_speech':'File:Second Bill of Rights Speech.ogv',
 'obama_speech':'File:20090124 WeeklyAddress.ogv',
}

def fetch(item):
    key,title=item
    query=urllib.parse.urlencode(dict(action='query',format='json',titles=title,prop='imageinfo',iiprop='url|extmetadata|size|sha1'))
    request=urllib.request.Request('https://commons.wikimedia.org/w/api.php?'+query,headers={'User-Agent':'PortraitResearch/1.0 academic project'})
    data=json.load(urllib.request.urlopen(request,timeout=60))
    info=next(iter(data['query']['pages'].values()))['imageinfo'][0]
    (ROOT/(key+'_source.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
    suffix=Path(urllib.parse.unquote(urllib.parse.urlparse(info['url']).path)).suffix
    path=ROOT/(key+suffix)
    if not path.exists():
        request=urllib.request.Request(info['url'].split('?')[0],headers={'User-Agent':'PortraitResearch/1.0 academic project'})
        with urllib.request.urlopen(request,timeout=120) as src,path.with_suffix(suffix+'.part').open('wb') as dst:
            while block:=src.read(1024*1024):dst.write(block)
        path.with_suffix(suffix+'.part').rename(path)
    actual=hashlib.sha1(path.read_bytes()).hexdigest()
    assert actual==info['sha1']
    print(key,path.stat().st_size,info['extmetadata'].get('LicenseShortName',{}).get('value'),'SHA1 verified',flush=True)

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    for item in SOURCES.items():
        try:fetch(item)
        except Exception as error:print(item[0],repr(error),flush=True)
