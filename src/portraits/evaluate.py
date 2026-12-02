"""Read saved geometry independently; optionally benchmark a 100-frame static cycle."""
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
from PIL import Image
from .arap import Solver
from .composite import mouth_composite, make_interior_patch, textured_interior
from .io import save_json, digest
from .mesh import edge_matrices
from .warp import inverse_warp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    manifest = json.loads((run/"run.json").read_text())
    mesh = np.load(run/"mesh.npz")
    p,t,c,a = [mesh[k] for k in ["P","T","control_ids","anchor_ids"]]
    targets = np.load(run/"targets.npz")
    poses = dict(zip(targets["names"].tolist(),targets["requested"]))
    length = json.loads((run/"poses.json").read_text())["rest_width"]
    inv = np.linalg.inv(edge_matrices(p,t))
    rows = {}
    for name,target in poses.items():
        v = np.load(run/f"{name}_vertices.npy")
        det = np.linalg.det(edge_matrices(v,t)@inv)
        error = np.linalg.norm(v[c]-target,axis=1)/length
        rows[name] = dict(foldovers=int(np.sum(det<=0)),min_determinant=float(det.min()),
                         tracking_rmse=float(np.sqrt(np.mean(error**2))),tracking_max=float(error.max()),
                         anchor_max=float(np.max(np.linalg.norm(v[a]-p[a],axis=1))))
    result = dict(run=run.name,mesh_hash_matches=digest(run/"mesh.npz")==manifest["mesh_hash"],
                  target_hash_matches=digest(run/"targets.npz")==manifest["target_hash"],saved_geometry=rows)
    if args.benchmark:
        # Neutral is byte-identical to the working source, verified in this run.
        image = np.array(Image.open(run/"neutral.png"))
        compositor = manifest["config"].get("compositor", "flat_fill")
        if compositor not in {"flat_fill", "textured_reveal"}:
            raise ValueError(f"Unknown compositor: {compositor}")
        patch = make_interior_patch(image,p[c]) if compositor == "textured_reveal" else None
        solver = Solver(p,t,c,a,length,manifest["config"]["motion_weight"])
        times,failures,iterations = [],0,[]
        for frame in range(110):
            # First 10 frames warm up; each solve starts from rest, as static runs do.
            phase = .5-.5*np.cos(2*np.pi*(frame-10)/25)
            target = poses["closed"]*(1-phase)+poses["slight"]*phase
            start = time.perf_counter()
            v,log = solver.solve(target)
            warped,_,_ = inverse_warp(image,p,v,t)
            if compositor == "textured_reveal":
                textured_interior(warped,p[c],v[c],patch,phase<1e-12)
            else:
                mouth_composite(warped,v[c],phase<1e-12)
            elapsed = time.perf_counter()-start
            if frame>=10:
                times.append(elapsed)
                failures += log["status"] == "line_search_failed"
                iterations.append(log["iterations"])
        result["benchmark"] = dict(compositor=compositor,frames=100,warmup_frames=10,mean_seconds=float(np.mean(times)),
             p95_seconds=float(np.percentile(times,95)),max_iterations=max(iterations),
             line_search_failures=failures,peak_ram_bytes=None,platform=platform.platform(),
             methodology="Rest initialization each frame; solve+warp+composite; excludes encoding and factorization",
             frame_seconds=times)
    save_json(run/"evaluation.json",result)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
