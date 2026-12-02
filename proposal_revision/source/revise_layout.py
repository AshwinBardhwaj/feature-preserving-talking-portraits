"""Less dense proposal revision using the figures4papers style helpers.

Run this file, rather than build_proposal.py, to reproduce the revised layout.
The base module supplies drawing primitives, artwork crops and document export.
"""
import build_proposal as b
from build_proposal import Page, M, W, CW, INK, GRAY, LINE, BLUE, RED, LIGHT, PALEBLUE
from pathlib import Path
from lxml import etree
import pymupdf as fitz

b.CAP1=('Proposed method. Red controls drive the lips and jaw; blue regions resist shape distortion while background anchors stay fixed. Both weight settings use the same targets and scale. Meshes and motion arrows are schematic; results are pending.')
b.CAP2=('Proposed tests. An explicit mask reveals an authored cavity beneath the lips. The comparison changes only regional deformation weights; mouth accuracy is measured alongside feature distortion. Implementation and results are pending.')

b.NARRATIVE=[
    'We want to make a painted portrait appear to speak without stretching the details that make it recognizable. Moving the mouth could also distort an eye, a pearl, or the direction of a brushstroke. We hypothesize that regional deformation constraints can preserve selected painted features while maintaining the intended mouth motion.',
    'We will start with a triangular mesh and a small set of lip and jaw controls. As-rigid-as-possible mesh editing [4] is a useful starting point because it penalizes local changes in shape. Our baseline will use uniform deformation weights. The proposed version will use larger penalties around manually selected features. These regions can still translate or rotate; only background anchors will stay fixed. Comparing the two versions will tell us whether this extra protection helps, and where it gets in the way of mouth motion.',
    'Our proposed images are Mona Lisa [1], Girl with a Pearl Earring [2], and Van Gogh’s Self-Portrait from 1889 [3]. They give us different problems: soft lip boundaries, a turned face with nearby jewelry, and directional brushwork. We downloaded reproductions at 2835 × 4289, 2112 × 2500, and 3142 × 4096 pixels, respectively. The source register records the museum identification and reuse terms. These are single RGB images: there is no underlying geometry, motion annotation, or view inside a closed mouth.',
    'The first experiment will use the Vermeer portrait without audio. We will try closed, slightly open, and wider mouth poses, checking lip separation, cavity appearance, texture stretching, and flipped triangles. An opening mask will remove face opacity inside the lips and reveal a tone-matched cavity that we author. The lip boundary will cover the seam. We are not recovering unseen teeth or other anatomy. If slight opening already looks wrong, we will revise the mouth design or change portraits before adding speech timing.',
    'For a speaking clip, we plan a short recording by a consenting team member and a matching transcript; selection and reuse permission are still pending. Forced alignment will supply phoneme timing, while authored mouth poses and interpolation will supply lip and jaw targets. Alignment alone will not predict jaw motion. Manually checked landmarks and masks will define the mesh and protection weights. After solving the mesh, we will use inverse piecewise-affine image warping and mouth compositing to produce each frame.',
    'We will keep the portrait, mesh, anchors, mouth targets, and cavity treatment identical in both versions. Planned checks are protected-region distortion from triangle Jacobians, foldovers from orientation reversal, and mouth-target error. We will also ask viewers about expressiveness and artistic fidelity; the study procedure remains to be decided. Tracking mouth error matters because a nearly frozen face could otherwise appear to preserve features well.',
    'We have defined the scope but have not implemented or evaluated the method. The first check-in will focus on the baseline and mouth-opening test; the second on protected deformation and comparisons across all three portraits. We need core results and clips by December 7, before the presentation. The schedule is in Figure 2. We plan to use Python, NumPy, SciPy, and OpenCV; the alignment tool, hardware requirements, and runtime still need checking. Each check-in will report what failed as well as what worked, and use those findings to choose the next experiment.'
]

def title(p,n,text):
    p.text(M,58,f'Figure {n}. {text}',19,bold=True)

def panel(p,letter,text,y,x=M):
    p.text(x,y,letter,11.5,bold=True)
    p.text(x+18,y,text,11.5,bold=True)

def caption(self,n,text):
    self.text(M,720,f'Figure {n}. '+text,10.1,width_=CW-12,leading=12)

Page.caption=caption

def figure1():
    p=Page();title(p,1,'Proposed method')
    panel(p,'A','Controls and protection regions (schematic)',86)
    box=p.crop('girl',(0,0,1,1),M,101,218,282)
    b.overlay(p,M,101,218,282,box)
    box=p.crop('girl',(.285,.285,.705,.640),285,101,283.8,282)
    b.overlay(p,285,101,283.8,282,box)
    # Retain the mesh images; remove the redundant labels beneath each image.
    p.ellipse(M+3,403,2.5,2.5,RED,RED)
    p.text(M+14,407,'Lip / jaw controls',11)
    p.rect(300,399,7,7,INK,INK)
    p.text(314,407,'Fixed background anchors',11)
    p.rect(M,419,9,9,PALEBLUE,BLUE,1,dash=True)
    p.text(M+16,428,'Protected regions: resist distortion, but can move.',11)

    panel(p,'B','Pipeline',463)
    panel(p,'C','Weights',463,x=435)
    # Sparse boxes give the two input branches clear reading order.
    p.box(M,478,64,34,'Portrait',fill='white',size=10.5)
    p.box(120,478,155,34,'Checked landmarks\n+ masks',fill='white',size=10.5)
    p.box(288,478,119,34,'Anchored\ntriangular mesh',fill='white',size=10.5)
    p.arrow([(107.2,495),(120,495)])
    p.arrow([(275,495),(288,495)])
    p.box(M,535,72,46,'Speech +\ntranscript',fill='white',size=10.5)
    p.box(126,535,73,46,'Phoneme\ntiming',fill='white',size=10.5)
    p.box(210,535,94,46,'Authored\nmouth poses',fill='white',size=10.5)
    p.box(315,535,92,46,'Interpolated\nlip / jaw\ntargets',fill='white',size=10.5)
    for a,c in [(115.2,126),(199,210),(304,315)]:p.arrow([(a,558),(c,558)])
    # The requested redundant alignment sentence has been removed.
    p.box(M,603,364,29,'Mesh + protection weights + motion targets',fill=PALEBLUE,stroke=BLUE,size=10.5)
    p.arrow([(407,495),(419,495),(419,617.5),(407,617.5)])
    p.arrow([(361,581),(361,603)])
    p.arrow([(225,632),(225,640),(78,640),(78,650)])
    nodes=[(M,70,'Constrained\nsolver'),(126,91,'Inverse\npiecewise-affine\nwarp'),(230,91,'Mouth mask\n+ cavity'),(334,73,'Animated\noutput')]
    for x,w,label in nodes:p.box(x,650,w,44,label,fill='white',size=10.2)
    for a,c in [(113.2,126),(217,230),(321,334)]:p.arrow([(a,672),(c,672)])
    p.text(435,491,'Uniform',11)
    b.patch_example(p,454,506,False)
    p.text(435,588,'Protected',11,color=BLUE)
    b.patch_example(p,454,603,True)
    p.caption(1,b.CAP1);p.check('figure_1')
    b.finalize_figure(p.fig,b.FIG/'figure_1_pipeline',dpi=300)

def figure2():
    p=Page();title(p,2,'Data and first experiments')
    panel(p,'A','Proposed artwork set',86)
    cols=[M,222,400.8];cw=168
    data=[
        ('mona','Mona Lisa [1]',(0,.02,1,.56),(.365,.275,.525,.330),(.32,.195,.54,.265),'Eye','Subtle lips, soft shading'),
        ('girl','Girl with a Pearl Earring [2]',(0,.14,1,.72),(.323,.488,.447,.564),(.576,.504,.673,.593),'Pearl','Turned face, nearby pearl'),
        ('gogh','Self-Portrait, 1889 [3]',(0,.02,1,.66),(.352,.425,.530,.495),(.425,.275,.610,.360),'Eye','Directional brushwork')]
    for x,(key,name,face,mouth,detail,detailname,challenge) in zip(cols,data):
        p.text(x,109,name,10.2,bold=True)
        p.crop(key,face,x,120,cw,112)
        p.text(x,246,'Mouth',10.2,color=GRAY)
        p.text(x+88,246,detailname,10.2,color=GRAY)
        p.crop(key,mouth,x,253,80,34,maxpx=500)
        p.crop(key,detail,x+88,253,80,34,maxpx=500)
        p.text(x,303,challenge,10.5)

    panel(p,'B','Mouth-opening test',337)
    xs=[M,177,311,445]
    labels=['Warped face','Opening mask','Authored cavity','Lip boundary']
    for x,label in zip(xs,labels):p.text(x,361,label,11)
    for i,x in enumerate(xs):
        p.rect(x,373,113.8,43,INK if i==1 else '#DEC6A9','none')
        if i==0:
            for yy in [383,394,407]:p.line([(x+5,yy),(x+108,yy-2)],'#CDB28F',.6,.6)
            b.mouth_shape(p,x+57,395,34,1.2,'#B68270','#9B6158',1)
        elif i==1:b.mouth_shape(p,x+57,395,34,10,'white',RED,1)
        elif i==2:b.mouth_shape(p,x+57,395,34,10,'#533B39','#533B39',.8)
        else:b.mouth_shape(p,x+57,395,34,10,'#533B39','#AF7566',3.5)
    for x in xs[:-1]:p.arrow([(x+117,395),(x+130,395)],GRAY)
    p.text(xs[0],433,'Closed',10.5,color=GRAY)
    p.text(xs[1],433,'White = opening',10.5,color=GRAY)
    p.text(xs[3],433,'Slightly open',10.5,color=GRAY)
    p.text(M,453,'Try closed → slight → wider. If slight opening fails, revise before adding audio.',10.7)

    panel(p,'C','Controlled comparison (planned)',484)
    p.text(M,505,'Hold fixed: portrait, mesh, anchors, mouth targets, and cavity.',11)
    p.text(M,523,'Change only: uniform vs. protected-region deformation weights.',11)
    p.text(M,541,'Measure: distortion, foldovers, mouth-target error, and viewer judgments.',11)

    panel(p,'D','Schedule',569)
    xsplit=150
    p.line([(M,581),(W-M,581)],GRAY,.8)
    p.text(M+5,595,'Date',10.5,bold=True)
    p.text(xsplit,595,'Deliverable',10.5,bold=True)
    p.line([(M,602),(W-M,602)],LINE,.7)
    schedule=[
        ('Nov 13','Initial proposal'),
        ('Nov 13–24','Check-in 1: one-portrait baseline clip; mouth-opening test'),
        ('Nov 30–Dec 4','Check-in 2: protected warp, three portraits, initial comparisons'),
        ('By Dec 7','Core results and clips ready before the presentation'),
        ('Dec 8 or 10','Two-minute presentation'),
        ('Dec 15','Final artifact and report')]
    for i,(date,item) in enumerate(schedule):
        y=617+16*i
        p.text(M+5,y,date,10.3,bold=i==3)
        p.text(xsplit,y,item,10.3,bold=i==3)
    p.line([(M,704),(W-M,704)],LINE,.7)
    p.caption(2,b.CAP2);p.check('figure_2')
    b.finalize_figure(p.fig,b.FIG/'figure_2_plan',dpi=300)

def body_images():
    # Export body-only SVGs with caption text actually removed, rather than
    # leaving a hidden caption outside the viewBox for importers to mishandle.
    for n,stem in [(1,'figure_1_pipeline'),(2,'figure_2_plan')]:
        doc=fitz.open(b.FIG/(stem+'.pdf'))
        doc[0].get_pixmap(matrix=fitz.Matrix(300/72,300/72),clip=fitz.Rect(M,40,W-M,706),alpha=False).save(b.FIG/f'figure_{n}_body.png')
        tree=etree.parse(str(b.FIG/(stem+'.svg')));root=tree.getroot()
        for text in root.findall('.//{http://www.w3.org/2000/svg}text'):
            if float(text.get('y','0'))>706:
                text.getparent().remove(text)
        root.set('viewBox',f'{M} 40 {CW} 666')
        root.set('width',f'{CW}pt');root.set('height','666pt')
        tree.write(b.FIG/f'figure_{n}_body.svg',encoding='utf-8',xml_declaration=True)

b.figure1=figure1;b.figure2=figure2;b.body_images=body_images

if __name__=='__main__':b.main()
