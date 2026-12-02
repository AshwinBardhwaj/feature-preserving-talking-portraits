import argparse
import json
import time
from pathlib import Path
import numpy as np
from .arap import Solver
from .io import save_json, digest
from .mesh import build_mesh,quality,validate_connectivity
from .poses import static_poses
from .validation import geometry_metrics,passes_geometry


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("runs/m1-calibration-001"))
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path("configs/prototype.json").read_text())
    old=np.load("runs/m0-m1-vermeer-A-004/mesh.npz")
    controls=old["P"][old["control_ids"]]
    start=time.perf_counter()
    p,t,c,a=build_mesh(433,512,controls,cfg["grid_spacing"],refine=True)
    prep=time.perf_counter()-start
    poses,length,normal=static_poses(controls)
    results=[]
    for weight in [.1,1.,10.,100.,1000.]:
        solver=Solver(p,t,c,a,length,weight)
        rows={}
        for name,target in poses.items():
            if name=="neutral": continue
            v,log=solver.solve(target)
            row=geometry_metrics(p,t,v,c,a,target,length,normal,log)
            row["pass"]=passes_geometry(row,cfg["gates"],ratios=name in ["slight","wider"])
            rows[name]=row
        results.append(dict(motion_weight=weight,passed=all(r["pass"] for r in rows.values()),poses=rows))
    eligible=[r["motion_weight"] for r in results if r["passed"]]
    selected=min(eligible) if eligible else None
    save_json(out/"sweep.json",dict(quality=quality(p,t),connectivity=validate_connectivity(p,t),
        mesh_seconds=prep,candidates=results,selected_motion_weight=selected,
        selection_rule="Smallest predeclared logarithmic candidate passing all static geometry/tracking and nonclosed aperture/jaw gates",
        source_mesh_hash=digest("runs/m0-m1-vermeer-A-004/mesh.npz"),
        calibration_scope="Vermeer development static poses only; gamma=1; no experimental arm comparison"))
    if selected is None:
        raise RuntimeError("No eligible calibration setting; inspect saved failures")
    cfg.update(motion_weight=selected,refine_mesh=True,compositor="textured_reveal",
               calibration="runs/m1-calibration-001/sweep.json")
    save_json(out/"selected_config.json",cfg)
    print(json.dumps(dict(selected=selected,quality=quality(p,t),passes=[(r["motion_weight"],r["passed"]) for r in results]),indent=2))


if __name__=="__main__": main()
