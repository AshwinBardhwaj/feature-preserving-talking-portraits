from portraits.brushstroke_review import *
from portraits.cheek_motion import CHEEK_IDS,cheek_tracks

for name in ['van_gogh','mona_lisa','rembrandt','young_woman']:
    source,p,t,c,a,st,ts,targets,w,n,aud,prov,mask,cfg=setup(name)
    landmarks=np.load(Path('data/gallery/portraits_crop')/(name+'_landmarks.npy'))
    cheeks=landmarks[CHEEK_IDS,:2]
    p,t,c,a,st,region=build_rig(source,landmarks,portrait_controls(name,landmarks),cheeks)
    tracks,meta=cheek_tracks(name,ts)
    tangent=np.array([n[1],-n[0]]);basis=np.stack([tangent,n],axis=1)
    requested=np.concatenate([targets,cheeks+tracks@basis.T*w],axis=1)
    area=np.linalg.det(edge_matrices(p,t))/2
    k=int(np.argmax(np.mean((targets[:,9:12]-targets[:,2:5])@n,axis=1)))
    baseline=Solver(p,t,c,a,w,100).solve(requested[k])[0]
    gates=json.loads(Path('runs/m1-vermeer-static-001/config.json').read_text())['gates']
    print(name,'cheek max',np.linalg.norm(tracks*w,axis=-1).max(),flush=True)
    for gain in [12,30,80]:
        weights,metric,info=triangle_stiffness(source,p,t,'anisotropic',gain=gain,anisotropy=.97)
        weights/=np.average(weights[~st],weights=area[~st])
        solver=Solver(p,t,c,a,w,100,weights=weights,metrics=metric)
        v,log=solver.solve(requested[k]);r=geometry_metrics(p,t,v,c,a,requested[k],w,n,log)
        print(gain,passes_geometry(r,gates),'max difference px',np.linalg.norm(v-baseline,axis=1).max(),'rmse',r['tracking_rmse'],log['status'],flush=True)
