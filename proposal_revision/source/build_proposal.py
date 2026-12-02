"""Build the initial proposal. All meshes, targets and mouth drawings are schematic.

No animation method, measurements or experimental results are implemented here.
Run from any directory: python path/to/source/build_proposal.py
"""
from pathlib import Path
import json, math, shutil, hashlib, zipfile, io
import numpy as np
from PIL import Image
from scipy.spatial import Delaunay
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_BREAK, WD_LINE_SPACING
import pymupdf as fitz
from publication_style import apply_publication_style, finalize_figure, PALETTE
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, Polygon, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / 'artwork'
FIG = ROOT / 'figures'
QA = ROOT / 'review'
for p in (FIG, QA, ROOT / 'credits'):
    p.mkdir(parents=True, exist_ok=True)
FONT_DIR = Path('C:/Windows/Fonts')
if (FONT_DIR / 'arial.ttf').exists():
    pdfmetrics.registerFont(TTFont('Measure', str(FONT_DIR/'arial.ttf')))
    pdfmetrics.registerFont(TTFont('MeasureBold', str(FONT_DIR/'arialbd.ttf')))
else:
    from matplotlib.font_manager import findfont
    pdfmetrics.registerFont(TTFont('Measure', findfont('DejaVu Sans')))
    pdfmetrics.registerFont(TTFont('MeasureBold', findfont('DejaVu Sans:weight=bold')))

W,H,M=612,792,43.2
CW=W-2*M
INK='#272727'; GRAY='#626A70'; LINE='#D5DBDF'; LIGHT='#F3F5F6'
BLUE=PALETTE['protection']; RED=PALETTE['motion']; PALEBLUE='#EEF3F6'
IMAGES={k:Image.open(ART/f).convert('RGB') for k,f in {
    'girl':'girl_pearl.jpg','mona':'mona_lisa.jpg','gogh':'van_gogh.jpg'}.items()}

CAP1=('Proposed portrait-animation pipeline. Manually checked facial landmarks define motion controls, while selected artistic features receive stronger deformation penalties and background vertices remain anchored. Speech alignment supplies phoneme timing; authored mouth-shape templates provide geometric targets. The solved mesh drives inverse image warping and mouth-interior compositing. Overlays and deformation examples are schematic; no experimental results are shown.')
CAP2=('Proposed artwork set and experimental plan. Three portraits expose different challenges in pose, shading, and painted texture. An explicit mouth-opening mask reveals an authored cavity beneath the warped lips. Controlled comparisons will isolate regional deformation protection while measuring distortion, foldovers, motion accuracy, and viewer preferences. Milestones prioritize an early visual prototype and substantive results for both check-ins.')

NARRATIVE=[
('We want to make a classical painted portrait appear to speak while keeping its distinctive details recognizable. The mouth and lower face should follow a short speech recording, while selected eye details, jewelry, and painted textures resist unwanted stretching. We hypothesize that regional deformation constraints can preserve selected painted features while maintaining the intended mouth motion.'),
('A classical geometric approach moves facial control points, deforms a triangular mesh, and warps the original image. As-rigid-as-possible mesh editing provides an established starting point for penalizing local shape changes [4]. Uniform deformation weights, however, do not explicitly prioritize a pearl or a carefully painted eye. Our contribution is a controlled investigation of region-specific weighting for painted talking portraits, not a claim of a new general-purpose talking-face system.'),
('We will manually check landmarks, mark protection masks, and anchor background vertices. A constrained deformation solver will fit lip and jaw targets while assigning larger distortion penalties to protected triangles. Protection can allow translation and rotation; only background anchors are fixed. The solved mesh will drive inverse piecewise-affine image warping. Forced alignment of speech and a transcript will supply phoneme timing; authored mouth-shape templates and interpolation will supply the geometric targets. Alignment alone does not predict jaw trajectories.'),
('Our proposed artwork set is Mona Lisa by Leonardo da Vinci (1503–1519), Girl with a Pearl Earring by Johannes Vermeer (c. 1665), and Vincent van Gogh’s Self-Portrait (1889; National Gallery of Art, 1998.74.5) [1–3]. Museum reproductions expose subtle shading, a turned face with nearby jewelry, and directional brushwork. These single RGB images contain no underlying geometry, motion labels, or view of a closed mouth’s interior. Downloaded source dimensions and reuse terms are recorded in the source register. We plan one short, clean recording by a consenting team member with a matching transcript; clip selection and permission are pending.'),
('Before adding speech timing, our first experiment will test closed, slightly open, and wider mouth poses on the Vermeer portrait. An explicit opening mask will reveal a tone-matched, authored cavity, with the lip boundary covering the compositing seam. No unseen teeth, tongue, or anatomy are recovered. We will inspect lip separation, cavity appearance, texture stretching, and mesh validity. If even slight opening is unconvincing, we will revise the mouth representation or portrait choice before investing in audio synchronization.'),
('Evaluation will compare uniform and protected-region weights with the same portrait, triangulation, anchors, mouth trajectory, and mouth-interior treatment. We will measure protected-region distortion using triangle deformation Jacobians, foldovers using orientation reversal, and mouth-target tracking error, alongside viewer judgments of expressiveness and artistic fidelity. The tracking measure prevents suppressed motion from counting as successful preservation. We will report the preservation–motion tradeoff, including failures; viewer study size and procedure remain to be specified.'),
('Scope is defined; implementation and feasibility experiments are pending. The Nov 13–24 check-in targets a baseline clip on one portrait and a mouth-opening experiment. The Nov 30–Dec 4 check-in targets protected deformation, three-portrait tests, and preliminary comparisons. Core results and presentation clips must be ready by Dec 7, before the Dec 8 or 10 presentation; the final artifact and report are due Dec 15. Each check-in will explain the tested idea, observed outcome, and next iteration. Core geometry and compositing: Python/NumPy/SciPy/OpenCV; alignment tooling, hardware needs, and runtime remain to be verified.'),
]

def width(s,size=10,bold=False):
    return stringWidth(s,'MeasureBold' if bold else 'Measure',size)

def wrap(s,maxwidth,size=10,bold=False):
    out=[]
    for para in s.split('\n'):
        line=''
        for word in para.split():
            test=(line+' '+word).strip()
            if line and width(test,size,bold)>maxwidth:
                out.append(line);line=word
            else:line=test
        out.append(line)
    return out

class Page:
    def __init__(self):
        self.fig=plt.figure(figsize=(8.5,11),dpi=100)
        self.ax=self.fig.add_axes([0,0,1,1])
        self.ax.set(xlim=(0,W),ylim=(H,0),aspect='equal')
        self.ax.set_axis_off()
        self.texts=[]
        self.z=1
    def text(self,x,y,s,size=10,color=INK,bold=False,align='left',width_=None,leading=None):
        lines=wrap(s,width_,size,bold) if width_ else s.split('\n')
        leading=leading or size*1.22
        for i,line in enumerate(lines):
            t=self.ax.text(x,y+i*leading,line,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=align,va='baseline',zorder=20)
            self.texts.append(t)
        return y+(len(lines)-1)*leading
    def rect(self,x,y,w,h,fill='none',stroke=LINE,lw=.7,alpha=1,dash=False):
        p=Rectangle((x,y),w,h,facecolor=fill,edgecolor=stroke,linewidth=lw,alpha=alpha,linestyle=(0,(3,2)) if dash else 'solid',zorder=5)
        self.ax.add_patch(p);return p
    def line(self,pts,color=LINE,lw=.8,alpha=1,dash=False):
        return self.ax.plot(*np.array(pts).T,color=color,linewidth=lw,alpha=alpha,linestyle=(0,(3,2)) if dash else '-',zorder=7)[0]
    def arrow(self,pts,color=INK,lw=.85):
        if len(pts)>2:self.line(pts[:-1],color,lw)
        self.ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=7,linewidth=lw,color=color,shrinkA=0,shrinkB=0,zorder=9))
    def ellipse(self,cx,cy,rx,ry,fill='none',stroke=LINE,lw=.8,alpha=1,dash=False):
        p=Ellipse((cx,cy),2*rx,2*ry,facecolor=fill,edgecolor=stroke,linewidth=lw,alpha=alpha,linestyle=(0,(3,2)) if dash else 'solid',zorder=9)
        self.ax.add_patch(p);return p
    def polygon(self,pts,fill='none',stroke=LINE,lw=.8,alpha=1,dash=False):
        self.ax.add_patch(Polygon(pts,closed=True,facecolor=fill,edgecolor=stroke,linewidth=lw,alpha=alpha,linestyle=(0,(3,2)) if dash else 'solid',zorder=8))
    def crop(self,key,box,x,y,w,h,maxpx=1500):
        im=IMAGES[key];iw,ih=im.size
        l,t,r,b=box
        # Adjust crop boundaries to output ratio; never distort an artwork.
        cx,cy=(l+r)/2,(t+b)/2; bw,bh=(r-l)*iw,(b-t)*ih
        if bw/bh>w/h:bw=bh*w/h
        else:bh=bw*h/w
        box=(cx-bw/iw/2,cy-bh/ih/2,cx+bw/iw/2,cy+bh/ih/2)
        l,t,r,b=box
        crop=im.crop((round(l*iw),round(t*ih),round(r*iw),round(b*ih)))
        crop.thumbnail((maxpx,maxpx),Image.Resampling.LANCZOS)
        self.ax.imshow(np.asarray(crop),extent=(x,x+w,y+h,y),interpolation='lanczos',zorder=1)
        self.rect(x,y,w,h,stroke=LINE,lw=.5)
        return box
    def panel(self,letter,title,y,x=M,size=11.3):
        self.text(x,y,letter,size=12,bold=True,color=BLUE)
        self.text(x+18,y,title,size=size,bold=True)
    def header(self,num,title,subtitle):
        self.text(M,49,'FEATURE-PRESERVING TALKING PORTRAITS',8.5,color=GRAY,bold=True)
        self.text(W-M,49,f'FIGURE {num}',8.5,color=GRAY,bold=True,align='right')
        self.text(M,72,title,20,bold=True)
        self.text(M,88,subtitle,9.5,color=GRAY)
    def box(self,x,y,w,h,label,fill=LIGHT,color=INK,stroke=LINE,size=10):
        self.rect(x,y,w,h,fill,stroke)
        ls=label.split('\n');leading=size*1.17
        baseline=y+h/2-(len(ls)-1)*leading/2+size*.34
        self.text(x+w/2,baseline,label,size,color,align='center',leading=leading)
    def check(self,name):
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer(); bad=[]
        for t in self.texts:
            b=t.get_window_extent(renderer).transformed(self.ax.transData.inverted())
            if b.x0<M-1 or b.x1>W-M+1 or min(b.y0,b.y1)<M-3 or max(b.y0,b.y1)>H-M+3:
                bad.append({'text':t.get_text(),'bounds':list(b.extents)})
        (QA/f'{name}_text_bounds.json').write_text(json.dumps(bad,indent=2),encoding='utf8')
        if bad:print('TEXT BOUND WARNINGS',name,bad)
    def caption(self,num,text):
        self.line([(M,687),(W-M,687)],LINE,.7)
        self.text(M,702,f'Figure {num}. '+text,9.6,width_=CW,leading=11.5)

def overlay(p,x,y,w,h,box):
    l,t,r,b=box
    def tr(pt):return (x+(pt[0]-l)/(r-l)*w,y+(pt[1]-t)/(b-t)*h)
    lip=[(.351,.516),(.369,.515),(.385,.520),(.405,.524),(.420,.524),(.401,.537),(.380,.543),(.362,.535)]
    jaw=[(.396,.587),(.472,.582),(.553,.558)]
    landmarks=[(.335,.355),(.345,.375),(.370,.375),(.440,.378),(.455,.395),(.490,.394),(.393,.415),(.376,.460),(.404,.476),(.340,.455),(.330,.515),(.352,.570),(.525,.461),(.586,.491),(.62,.55)]+lip+jaw
    pts=np.array([(xx,yy) for yy in [.12,.27,.43,.65,.83,.95] for xx in [.10,.27,.55,.77,.92]]+landmarks)
    tri=Delaunay(pts)
    clip=Rectangle((x,y),w,h,transform=p.ax.transData)
    edges=set()
    for tria in tri.simplices:
        for i,j in [(0,1),(1,2),(2,0)]:edges.add(tuple(sorted((tria[i],tria[j]))))
    for i,j in edges:
        ln=p.line([tr(pts[i]),tr(pts[j])],'#F4F6F7',.45,.31);ln.set_clip_path(clip)
    regions=[(.345,.375,.036,.024),(.455,.395,.044,.024),(.390,.426,.025,.045),(.620,.550,.033,.034)]
    for cx,cy,rx,ry in regions:
        xx,yy=tr((cx,cy));ex=rx/(r-l)*w;ey=ry/(b-t)*h
        e=p.ellipse(xx,yy,ex,ey,BLUE,BLUE,1,.24);e.set_clip_path(clip)
        e=p.ellipse(xx,yy,ex,ey,'none','#9ABED4',.9,1,True);e.set_clip_path(clip)
    for pt in lip+jaw:
        xx,yy=tr(pt)
        if x<xx<x+w and y<yy<y+h:p.ellipse(xx,yy,1.8,1.8,RED,'white',.35)
    for pt in [(.10,.12),(.92,.12),(.10,.65),(.92,.83),(.10,.95)]:
        xx,yy=tr(pt)
        if x<xx<x+w and y<yy<y+h:p.rect(xx-2,yy-2,4,4,'#111111','white',.6)
    for start,end in [((.382,.545),(.382,.570)),((.474,.585),(.479,.612)),((.416,.520),(.444,.524))]:
        a,bp=tr(start),tr(end)
        if x<a[0]<x+w and y<a[1]<y+h and x<bp[0]<x+w and y<bp[1]<y+h:p.arrow([a,bp],RED,1.1)

def patch_example(p,x,y,regional=False):
    pts=np.array([[0,0],[39,0],[78,0],[0,32],[39,32],[78,32]],float)+[x,y]
    triangles=[(0,1,3),(1,4,3),(1,2,4),(2,5,4)]
    for i,t in enumerate(triangles):
        p.polygon(pts[list(t)],fill=PALEBLUE if regional and i<2 else 'white',stroke=BLUE if regional and i<2 else '#949CA2',lw=1.6 if regional and i<2 else .8,dash=regional and i<2)
    for i in [0,2]:p.rect(pts[i,0]-1.8,pts[i,1]-1.8,3.6,3.6,INK,INK,.5)
    p.ellipse(x+39,y+32,2.3,2.3,RED,RED,.5)
    p.arrow([(x+39,y+35),(x+39,y+47)],RED,1)

def figure1():
    p=Page();p.header(1,'Proposed pipeline & constraints','Scope defined; implementation and feasibility experiments pending.')
    p.panel('A','Proposed controls and protection regions — schematic',110)
    b=p.crop('girl',(0,0,1,1),M,122,204,242);overlay(p,M,122,204,242,b)
    b=p.crop('girl',(.285,.285,.705,.640),280,122,288.8,242);overlay(p,280,122,288.8,242,b)
    p.text(M,378,'Girl with a Pearl Earring [2]',10,bold=True)
    p.text(280,378,'Enlarged face • same schematic controls',10,bold=True)
    p.ellipse(M+3,394,2.4,2.4,RED,RED)
    p.text(M+13,397,'Motion controls',10)
    p.rect(194,390,7,7,INK,INK)
    p.text(207,397,'Background anchors: fixed position',10)
    p.rect(M,404,9,8,PALEBLUE,BLUE,1,dash=True)
    p.text(M+15,412,'Protected regions: stronger resistance to shape distortion',10)
    p.text(M,426,'Protection permits translation or rotation; lip and jaw controls remain free to move.',10,color=GRAY)
    p.line([(M,438),(W-M,438)],LINE)
    p.panel('B','Proposed data flow',455)
    p.panel('C','Weight change',455,x=427,size=10.5)
    # Two branches, each ordered left to right, meet only after target generation.
    p.box(M,466,69,33,'Portrait')
    p.box(123,466,154,33,'Manually checked\nlandmarks + masks')
    p.box(288,466,121,33,'Anchored\ntriangular mesh')
    p.arrow([(M+69,482.5),(123,482.5)])
    p.arrow([(277,482.5),(288,482.5)])
    p.box(M,514,76,43,'Speech +\ntranscript')
    p.box(130,514,72,43,'Phoneme\ntiming')
    p.box(213,514,93,43,'Authored mouth-\nshape templates')
    p.box(317,514,92,43,'Interpolated\nlip/jaw targets')
    for a,b in [(119.2,130),(202,213),(306,317)]:p.arrow([(a,535.5),(b,535.5)])
    p.text(M,572,'Alignment gives timing; authored poses give geometry.',9.7,color=GRAY)
    p.box(M,584,366,30,'Mesh + protected-region weights + motion targets',PALEBLUE,stroke=BLUE)
    p.arrow([(409,482.5),(418,482.5),(418,599),(409,599)])
    p.arrow([(363,557),(363,580),(363,584)])
    p.arrow([(226,614),(226,620),(78,620),(78,629)])
    nodes=[(M,70,'Constrained\ndeformation\nsolver'),(124,93,'Inverse\npiecewise-affine\nimage warp'),(228,96,'Opening mask\n+ cavity\ncompositing'),(335,74,'Proposed\nanimated\noutput')]
    for x,w,t in nodes:p.box(x,629,w,45,t,size=9.8)
    for a,b in [(113.2,124),(217,228),(324,335)]:p.arrow([(a,651.5),(b,651.5)])
    p.text(427,474,'Baseline: uniform',10)
    patch_example(p,450,486,False)
    p.text(427,548,'Proposed: regional',10,color=BLUE)
    patch_example(p,450,560,True)
    p.text(427,622,'Same targets, anchors\nand display scale.\nOnly penalties differ.',9.8,leading=11.7)
    p.text(427,657,'Conceptual illustration;\ncomparison not yet measured.',9.2,color=GRAY,leading=11)
    p.caption(1,CAP1);p.check('figure_1')
    finalize_figure(p.fig,FIG/'figure_1_pipeline',dpi=300)

def mouth_shape(p,cx,cy,rx,ry,fill,stroke=RED,lw=1.0):
    # Lens-shaped authored opening; no inferred anatomy.
    verts=[(cx-rx,cy),(cx-rx*.42,cy-ry),(cx+rx*.42,cy-ry),(cx+rx,cy),
           (cx+rx*.42,cy+ry),(cx-rx*.42,cy+ry),(cx-rx,cy)]
    codes=[MPath.MOVETO]+[MPath.CURVE4]*6
    p.ax.add_patch(PathPatch(MPath(verts,codes),facecolor=fill,edgecolor=stroke,linewidth=lw,zorder=10))

def figure2():
    p=Page();p.header(2,'Artwork & experimental plan','Proposed data, first feasibility test, controlled evaluation, and milestones.')
    p.panel('A','Proposed artwork set',109)
    cols=[M,222,400.8];cw=168
    data=[
      ('mona','Mona Lisa [1]',(0,.02,1,.56),(.365,.275,.525,.330),(.32,.195,.54,.265),'Eye detail','Subtle mouth shape;\nsoft tonal transitions.','2835 × 4289 • Louvre / Commons'),
      ('girl','Girl with a Pearl Earring [2]',(0,.14,1,.72),(.323,.488,.447,.564),(.576,.504,.673,.593),'Pearl','Turned face;\nnearby jewelry.','2112 × 2500 • Mauritshuis'),
      ('gogh','Self-Portrait, 1889 [3]',(0,.02,1,.66),(.352,.425,.530,.495),(.425,.275,.610,.360),'Painted eye','Directional painted texture;\nbeard near the lips.','3142 × 4096 • NGA'),
    ]
    for x,(key,title,face,mouth,feature,featurelabel,challenge,dim) in zip(cols,data):
        p.text(x,125,title,10.0,bold=True)
        p.crop(key,face,x,133,cw,94,maxpx=1000)
        p.text(x,240,'Mouth',9.5,color=GRAY)
        p.text(x+87,240,featurelabel,9.5,color=GRAY)
        p.crop(key,mouth,x,246,80,35,maxpx=500)
        p.crop(key,feature,x+88,246,80,35,maxpx=500)
        p.text(x,294,challenge,10,leading=12)
        p.text(x,319,dim,8.6,color=GRAY)
    p.text(M,335,'Single RGB images: no geometry, motion labels, or observed closed-mouth interior.',10)
    p.rect(M,343,CW,31,PALEBLUE,'none')
    p.text(M+8,355,'Audio: one short, clean team recording + transcript; selection pending.',10)
    p.text(M+8,367,'Planned acquisition: consenting team member; record reuse permission before capture.',9.5,color=GRAY)
    p.panel('B','Proposed mouth rendering • implementation to be tested',392)
    xs=[M,139,235,331]
    labels=['1  Warped face','2  Opening mask','3  Authored cavity','4  Lip boundary']
    for x,label in zip(xs,labels):p.text(x,409,label,9.8,bold=True)
    # Visible layers; mask is an explicit binary image, white means remove face opacity.
    p.rect(xs[0],417,78,36,'#DEC6A9','none')
    for yy in [424,433,445]:p.line([(xs[0]+4,yy),(xs[0]+74,yy-2)],'#CDB28F',.55,.6)
    mouth_shape(p,xs[0]+39,435,24,2.5,'#B68270','#9B6158',.7)
    p.rect(xs[1],417,78,36,INK,'none')
    mouth_shape(p,xs[1]+39,435,24,9,'white',RED,.9)
    p.rect(xs[2],417,78,36,'#DEC6A9','none')
    mouth_shape(p,xs[2]+39,435,24,9,'#533B39','#533B39',.8)
    p.rect(xs[3],417,78,36,'#DEC6A9','none')
    mouth_shape(p,xs[3]+39,435,24,9,'#533B39','#AF7566',3.5)
    for a,b in [(121,139),(217,235),(313,331)]:p.arrow([(a+3,435),(b-3,435)],GRAY,.8)
    p.text(xs[1],466,'White = opening',9.4)
    p.text(xs[3],466,'Covers the seam',9.4)
    p.text(442,409,'Two test states',9.8,bold=True)
    p.text(442,425,'Closed',9.4)
    mouth_shape(p,543,422,22,.5,'#AD7364','#9B6158',1.6)
    p.text(442,449,'Slightly open',9.4)
    mouth_shape(p,543,446,22,6,'#533B39','#AF7566',2.6)
    p.text(M,480,'Face opacity = 1 − opening mask. A cavity behind an opaque face stays hidden.',10)
    p.text(M,494,'First test: closed → slight → wider. Check lips, cavity, texture stretch, and foldovers.',10)
    p.text(M,508,'If slight opening fails → revise mouth design or portrait before audio synchronization.',10,color=RED)
    p.panel('C','Controlled evaluation — results pending',529)
    p.text(M,544,'Shared:',10,bold=True)
    p.text(M+41,544,'portrait, triangulation, anchors,',10)
    p.text(M,556,'mouth trajectory, and mouth-interior treatment.',10)
    p.text(M,572,'Vary only:',10,bold=True)
    p.text(M+56,572,'uniform vs. protected-region weights.',10)
    p.text(M,586,'Motion suppression alone is not success.',10,color=BLUE)
    p.text(312,544,'Planned measurements',10,bold=True)
    p.text(312,557,'• Protected distortion: triangle Jacobians\n• Foldovers: orientation reversal\n• Mouth-target tracking error\n• Viewers: expressiveness + artistic fidelity',9.7,leading=11.7)
    p.panel('D','Milestones • core results ready before December 8',614)
    dates=[('Nov 13','Initial proposal.'),('Nov 13–24 · Check-in 1','One-portrait baseline clip;\nfirst mouth-opening test.'),('Nov 30–Dec 4 · Check-in 2','Protected warp; 3 portraits;\npreliminary comparisons.'),('By Dec 7','Core results + presentation clips.'),('Dec 8 or 10','Two-minute presentation.'),('Dec 15','Final artifact and report.')]
    for i,(date,desc) in enumerate(dates):
        x=cols[i%3];y=629 if i<3 else 669
        p.text(x,y,date,9.6,bold=True,color=BLUE if i==3 else INK)
        p.text(x,y+12,desc,9.1,leading=10.5)
    p.caption(2,CAP2);p.check('figure_2')
    finalize_figure(p.fig,FIG/'figure_2_plan',dpi=300)

def make_narrative_pdf():
    p=Page()
    p.text(M,49,'UC BERKELEY  •  CS180/280A  •  FALL 2026',9,color=GRAY,bold=True)
    p.text(W-M,49,'INITIAL PROPOSAL  |  NOV 13',9,color=GRAY,align='right')
    p.text(M,77,'Feature-Preserving Talking Portraits:',20,bold=True)
    p.text(M,99,'Constrained Mesh Warping for Classical Paintings',15.6,bold=True)
    p.line([(M,111),(W-M,111)],LINE)
    y=130
    for para in NARRATIVE:
        y=p.text(M,y,para,10.5,width_=CW-4,leading=12.6)+20
    p.text(M,739,'Artwork sources [1–3] and method reference [4]: see the companion source register.',9,color=GRAY)
    p.check('narrative')
    finalize_figure(p.fig,QA/'narrative_layout',formats=['pdf','png'],dpi=150)

def add_svg_version(doc,picture,svg_path):
    """Keep a PNG fallback and embed the editable SVG for modern Word clients."""
    from docx.opc.part import Part
    from docx.opc.packuri import PackURI
    svg_bytes=svg_path.read_bytes()
    name=PackURI('/word/media/'+svg_path.name)
    part=Part(name,'image/svg+xml',svg_bytes,doc.part.package)
    rid=doc.part.relate_to(part,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/image')
    blip=picture._inline.graphic.graphicData.pic.blipFill.blip
    extlist=OxmlElement('a:extLst');ext=OxmlElement('a:ext')
    ext.set('uri','{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
    from lxml import etree
    el=etree.SubElement(ext,'{http://schemas.microsoft.com/office/drawing/2016/SVG/main}svgBlip')
    el.set(qn('r:embed'),rid);extlist.append(ext);blip.append(extlist)

def body_images():
    """Crop the content above the caption to preserve native Word captions."""
    from lxml import etree as ET
    for n,stem in [(1,'figure_1_pipeline'),(2,'figure_2_plan')]:
        doc=fitz.open(FIG/(stem+'.pdf'))
        # Exact same figure body width as Word's text column.
        body_top=40  # Include the full ascenders of the small running header.
        box=fitz.Rect(M,body_top,W-M,685)
        doc[0].get_pixmap(matrix=fitz.Matrix(300/72,300/72),clip=box,alpha=False).save(FIG/f'figure_{n}_body.png')
        tree=ET.parse(FIG/(stem+'.svg'));root=tree.getroot()
        root.set('viewBox',f'{M} {body_top} {CW} {685-body_top}')
        root.set('width',f'{CW}pt');root.set('height',f'{685-body_top}pt')
        tree.write(FIG/f'figure_{n}_body.svg',encoding='utf-8',xml_declaration=True)

def create_docx():
    doc=Document();sec=doc.sections[0]
    sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(.6)
    normal=doc.styles['Normal'];normal.font.name='Arial';normal.font.size=Pt(10.5)
    normal.font.color.rgb=RGBColor.from_string('272727')
    normal.paragraph_format.space_after=Pt(7)
    normal.paragraph_format.line_spacing=Pt(12.6)
    normal.paragraph_format.widow_control=True
    p=doc.add_paragraph();p.paragraph_format.space_after=Pt(11)
    r=p.add_run('UC BERKELEY  •  CS180/280A  •  FALL 2026    |    INITIAL PROPOSAL  •  NOV 13')
    r.font.size=Pt(9);r.bold=True;r.font.color.rgb=RGBColor.from_string('626A70')
    p=doc.add_paragraph();p.paragraph_format.space_after=Pt(4);p.paragraph_format.line_spacing=Pt(24)
    r=p.add_run('Feature-Preserving Talking Portraits:');r.font.size=Pt(20);r.bold=True
    p=doc.add_paragraph();p.paragraph_format.space_after=Pt(14);p.paragraph_format.line_spacing=Pt(19)
    r=p.add_run('Constrained Mesh Warping for Classical Paintings');r.font.size=Pt(15.5);r.bold=True
    for para in NARRATIVE:doc.add_paragraph(para)
    p=doc.add_paragraph('Artwork sources [1–3] and method reference [4]: see the companion source register.')
    for r in p.runs:r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string('626A70')
    for n,cap in [(1,CAP1),(2,CAP2)]:
        p=doc.add_paragraph();p.paragraph_format.page_break_before=True
        p.paragraph_format.space_before=Pt(0);p.paragraph_format.space_after=Pt(0)
        p.paragraph_format.line_spacing=1
        pic=p.add_run().add_picture(str(FIG/f'figure_{n}_body.png'),width=Inches(7.3))
        pic._inline.docPr.set('descr',f'Figure {n}. '+cap)
        # Keep Word figure rendering broadly compatible. Editable SVG text,
        # paths, and embedded artwork are supplied separately in figures/.
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=Pt(11.2)
        r=p.add_run(f'Figure {n}. ');r.bold=True
        p.add_run(cap)
        for r in p.runs:r.font.size=Pt(9.6)
    doc.core_properties.title='Feature-Preserving Talking Portraits: Constrained Mesh Warping for Classical Paintings'
    doc.core_properties.subject='UC Berkeley CS180/280A, Fall 2026 — Initial project proposal'
    doc.core_properties.author='Project team'
    doc.core_properties.comments='Proposed design only. No implementation or experimental results are claimed.'
    doc.save(ROOT/'initial_proposal.docx')
    (ROOT/'source'/'narrative.txt').write_text('\n\n'.join(NARRATIVE),encoding='utf8')

def assemble_pdfs():
    figures=fitz.open()
    for stem in ['figure_1_pipeline','figure_2_plan']:
        with fitz.open(FIG/(stem+'.pdf')) as d:figures.insert_pdf(d)
    figures.save(ROOT/'proposal_figures.pdf')
    full=fitz.open()
    with fitz.open(QA/'narrative_layout.pdf') as d:full.insert_pdf(d)
    full.insert_pdf(figures)
    full.save(ROOT/'initial_proposal_layout.pdf')

def main():
    apply_publication_style()
    figure1();figure2();make_narrative_pdf();body_images();create_docx();assemble_pdfs()
    print('Built figures, editable DOCX, and PDFs at',ROOT)
    print('Narrative words:',len(' '.join(NARRATIVE).split()))

if __name__=='__main__':main()
