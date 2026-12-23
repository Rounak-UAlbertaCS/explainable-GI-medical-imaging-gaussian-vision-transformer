"""Scores every synthetic 3D test mesh with the final GViT 3D model (tag full3d) and keeps the best 2 per class
for the demo, chosen automatically. Kept: correct prediction, and for lesion classes a pointing hit (the
strongest Gaussian/token attribution on the most-attended view falls inside the true lesion).
Score = p(true) x share of the top-10% attribution that lies on the lesion (p(true) alone for Normal Mucosa).
Output: realtime_demo/best_3d/<class>__<sample>/ (12 views + meta.npz).   Usage: python realtime_demo/select_best_3d.py"""
import glob, importlib.util, os, shutil, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py")
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
v5.RUN_TAG = "full3d"
meta = v5.MODEL_REGISTRY[next(d for d in v5.MODEL_REGISTRY if d.startswith("GViT-v2"))]
pl = v5.load_checkpoint_payload(v5.get_checkpoint_paths(meta, mode="3D")[0])
classes = list(pl["classes"])
m = v5.UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(classes), is_gvit=2, pretrained=False)
m.load_state_dict(pl["state_dict"], strict=False); m = m.to(dev).eval()

out = os.path.join(HERE, "best_3d"); shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
n_ok = n_all = 0
for cdir in sorted(glob.glob(os.path.join("gi3d-synthetic", "test", "*"))):
    cls = os.path.basename(cdir); y = classes.index(cls); cands = []
    for sdir in sorted(glob.glob(os.path.join(cdir, "*"))):
        s = v5.load_3d_sample(sdir)
        sal, rel, logits = v5.token_attribution_mv(m, s["views"], None, dev, return_extra=True)
        p = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        n_all += 1; n_ok += int(p.argmax() == y)
        if p.argmax() != y:
            continue
        if cls.lower().startswith("normal") or not s["has_masks"]:
            cands.append((float(p[y]), sdir, float(p[y]), 1.0)); continue
        v = int(np.argmax(m.last_view_weights[0].float().cpu().numpy()))
        sm, mk = np.asarray(sal[v], np.float32), s["view_masks"][v]
        if not mk.any() or not mk.flat[int(np.argmax(sm))]:
            continue                                   # no pointing hit on the most-attended view
        top = sm >= np.quantile(sm, 0.9)
        inmask = float(sm[top & mk].sum() / (sm[top].sum() + 1e-12))
        cands.append((float(p[y]) * inmask, sdir, float(p[y]), inmask))
    for sc, sdir, pt, im in sorted(cands, reverse=True)[:2]:
        shutil.copytree(sdir, os.path.join(out, f"{cls}__{os.path.basename(sdir)}"))
        print(f"{cls:<16} {os.path.basename(sdir)}  p={pt:.2f}  attribution on lesion={im * 100:.0f}%", flush=True)
print(f"accuracy on all {n_all} test meshes: {n_ok / max(1, n_all) * 100:.1f}%")
