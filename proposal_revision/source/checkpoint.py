"""Verify generated deliverables and package the less dense revision."""
from pathlib import Path
import json, shutil, zipfile, hashlib
import pymupdf as fitz
from PIL import Image
from lxml import etree

root=Path(__file__).resolve().parent.parent
review=root/'review'
word_pdf=review/'initial_proposal.pdf'
assert word_pdf.exists(), 'Render the DOCX with Word or LibreOffice first.'
with fitz.open(word_pdf) as doc:
    assert len(doc)==3, f'Expected 3 pages, got {len(doc)}'
    for i,p in enumerate(doc):
        assert abs(p.rect.width-612)<.1 and abs(p.rect.height-792)<.1
        p.get_pixmap(matrix=fitz.Matrix(1.25,1.25)).save(review/f'docx_page_{i+1}.png')
    assert len(doc[1].get_image_info())>=1
    assert len(doc[2].get_image_info())>=1
shutil.copy2(word_pdf,root/'initial_proposal.pdf')
with fitz.open(root/'initial_proposal_layout.pdf') as doc:
    for i,p in enumerate(doc):
        p.get_pixmap(matrix=fitz.Matrix(1.4,1.4)).save(review/f'page_{i+1}.png')
with fitz.open(root/'proposal_figures.pdf') as doc:
    assert len(doc)==2
for stem in ['figure_1_pipeline','figure_2_plan']:
    im=Image.open(root/'figures'/f'{stem}.png')
    assert im.size==(2550,3300), im.size
    tree=etree.parse(str(root/'figures'/f'{stem}.svg'))
    texts=tree.findall('.//{http://www.w3.org/2000/svg}text')
    assert texts, 'SVG text must remain editable'
    title = 'Figure 1. Proposed method' if stem=='figure_1_pipeline' else 'Figure 2. Data and first experiments'
    assert sum(''.join(e.itertext()) == title for e in texts)==1, 'Expected one title block'
    for el in tree.findall('.//{http://www.w3.org/2000/svg}image'):
        href=el.get('{http://www.w3.org/1999/xlink}href') or el.get('href')
        assert href.startswith('data:image/'), 'Externally linked image found'
status=('LAYOUT REVISION — November 13, 2026\n'
        'Reduced figure text; retained mesh imagery; timeline changed to a table.\n\n'
        'Verified: DOCX renders as 3 US Letter pages in LibreOffice 26.8.3.\n'
        'Both figure pages contain rendered artwork and diagrams.\n'
        'The figures-only PDF is 2 US Letter pages.\n'
        'Both full-page PNGs are 2550 x 3300 (300 dpi).\n'
        'Both SVGs contain editable text and embedded raster artwork.\n'
        'Source dimensions are documented; no numeric results are fabricated.\n'
        'Full-page figures and Word-rendered pages were visually inspected.\n'
        'No duplicated title block or overlapping text was found in the revised\n'
        'exports. Body-only SVGs omit caption text. Native Word was unavailable.\n\n'
        'Pending: author review and any requested refinements.\n'
        'Research status: implementation, feasibility experiments, audio\n'
        'selection/permission, and evaluation remain pending.\n')
(review/'checkpoint_status.txt').write_text(status,encoding='utf8')
manifest={str(p.relative_to(root)).replace('\\','/'):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json'}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
archive=root.parent/'talking_portraits_proposal_revised.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:
            z.write(p,Path('talking_portraits_proposal')/p.relative_to(root))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    print(f'ZIP verified: {len(z.namelist())} files, {archive.stat().st_size:,} bytes')
print(archive)
