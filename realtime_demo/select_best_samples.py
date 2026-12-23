"""Picks the best 2D images and 3D meshes for the demo automatically (no hand-picking), from the GViT rows
of the benchmark results. Run on the server in ~/mm803:  python select_best_samples.py
2D  (benchmark_2d_clean/local_inference_per_image.csv): correct predictions only;
    score = p(true class) x Local Reliance Score (masking the explained region must hurt more than a control);
    best image per class -> best_samples/2d/<class>__<image>
3D  (benchmark_3d_full_gtok/xai3d_per_sample.csv): correct predictions with a pointing hit;
    score = p(true) x surface AUROC x top-k IoU (lesion classes), p(true) for Normal Mucosa;
    best 2 meshes per class -> best_samples/3d/<class>__<sample>/ (12 views + meta.npz)"""
import csv, glob, os, shutil

GV = "GViT-v2-Base"
out = "best_samples"
shutil.rmtree(out, ignore_errors=True)
os.makedirs(f"{out}/2d"); os.makedirs(f"{out}/3d")

rows = [r for r in csv.DictReader(open("benchmark_2d_clean/local_inference_per_image.csv")) if r["model"] == GV]
best = {}
for r in rows:
    if r["true"] != r["pred"]:
        continue
    s = float(r["p0"]) * max(float(r["lrs_pp"]), 0.0)
    if s > best.get(r["true"], (-1,))[0]:
        best[r["true"]] = (s, r)
for cls, (s, r) in sorted(best.items()):
    src = (glob.glob(f"kvasir-split/*/{cls}/{r['image']}") + glob.glob(f"**/{cls}/{r['image']}", recursive=True))[0]
    shutil.copy(src, f"{out}/2d/{cls}__{r['image']}")
    print(f"2D {cls:<24} p={float(r['p0']):.2f} LRS={float(r['lrs_pp']):.1f} pp  {src}")

rows = [r for r in csv.DictReader(open("benchmark_3d_full_gtok/xai3d_per_sample.csv")) if r["model"] == GV]
by = {}
for r in rows:
    if r["correct"] != "1":
        continue
    normal = r["true"].lower().startswith("normal")
    if not normal and r["pointing_hit"] != "1":
        continue
    s = float(r["p_true"]) * (1.0 if normal else float(r["auroc_3d"]) * float(r["topk_iou_3d_pct"]) / 100.0)
    by.setdefault(r["true"], []).append((s, r))
for cls, lst in sorted(by.items()):
    for s, r in sorted(lst, key=lambda t: -t[0])[:2]:
        src = f"gi3d-synthetic/test/{cls}/{r['sample']}"
        shutil.copytree(src, f"{out}/3d/{cls}__{r['sample']}")
        print(f"3D {cls:<16} {r['sample']} p={float(r['p_true']):.2f} AUROC={r['auroc_3d'][:5]} IoU={r['topk_iou_3d_pct'][:4]}%")
