"""Writes mesh.obj (vertices + triangle faces from meta.npz) into every folder of realtime_demo/best_3d,
so each 3D test sample can also be uploaded as a single .obj file.   Usage: python realtime_demo/export_obj.py"""
import glob, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for d in sorted(glob.glob(os.path.join(HERE, "best_3d", "*"))):
    z = np.load(os.path.join(d, "meta.npz"))
    v, f = z["vertices"], z["faces"]
    with open(os.path.join(d, "mesh.obj"), "w") as fh:
        fh.write(f"# {os.path.basename(d)}: synthetic GI test mesh ({len(v)} vertices, {len(f)} faces)\n")
        fh.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
    print(os.path.basename(d), len(v), "vertices", len(f), "faces")
