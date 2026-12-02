from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from portraits.gallery import *
from portraits.dental import fit_dental_model,render_dental_interior
from portraits.dental_v2 import render_dental_interior as render_flat_dental

out=Path('runs/teeth-previews');out.mkdir(exist_ok=True)
for name in ART_CLIPS:
    image=np.asarray(Image.open(Path('data/gallery/portraits_crop')/(name+'.png')))
    landmarks=np.load(Path('data/gallery/portraits_crop')/(name+'_landmarks.npy'))
    controls=portrait_controls(name,landmarks)
    p,t,c,a,stationary,region=build_rig(image,landmarks,controls)
    _,motion_y,_,_=motion(name)
    targets,width,normal=targets_from_motion(motion_y,p[c[:32]],p[c[32:]])
    index=np.argmax(np.mean((targets[:,9:12]-targets[:,2:5])@normal,axis=1))
    v,log=Solver(p,t,c,a,width,100).solve(targets[index])
    warped,_,_=inverse_warp(image,p,v,t)
    before,_=textured_interior(warped,p[c],v[c],make_interior_patch(image,p[c]))
    model=fit_dental_model(image,p[c],envelope=targets);after,_,_=render_dental_interior(before,v[c],model)
    before,_,_=render_flat_dental(before,v[c],model)
    center=(controls[0]+controls[6])/2
    box=(int(center[0]-width*.8),int(center[1]-width*.5),int(center[0]+width*.8),int(center[1]+width*.75))
    sheet=Image.new('RGB',(960,280),'white')
    for i,(panel,label) in enumerate([(image,'Source'),(before,'Previous 2.5D teeth'),(after,'3D arches and cheek occlusion')]):
        crop=Image.fromarray(panel).crop(box);crop.thumbnail((320,250));sheet.paste(crop.resize((320,250)),(i*320,0))
        ImageDraw.Draw(sheet).text((i*320+8,258),label,fill='black')
    sheet.save(out/(name+'.jpg'),quality=95)
    if name=='van_gogh':
        old=regularize_controls(map_controls(landmarks));new=regularize_controls(controls)
        overlay=Image.new('RGB',(960,400),'white')
        for i,(points,label) in enumerate([(old,'Old fit on moustache'),(new,'Corrected M-shaped lip contour')]):
            panel=Image.fromarray(image);draw=ImageDraw.Draw(panel)
            for ids,color in [(slice(0,7),'cyan'),(slice(7,14),'cyan'),(slice(18,25),'yellow'),(slice(25,32),'yellow')]:
                draw.line([tuple(q) for q in points[ids]],fill=color,width=1)
            overlay.paste(panel.crop(box).resize((480,375)),(i*480,0))
            ImageDraw.Draw(overlay).text((i*480+8,382),label,fill='black')
        overlay.save(out/'van_gogh_mesh_correction.jpg',quality=95)
