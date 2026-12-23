"""Lesion-focused demo, selected automatically (no hand-picking):
scan every held-out TEST video of the lesion classes with the clean GViT (Gaussian attribution, every 10 frames),
score each 10-s segment by mean(prob of the true class) x mean(attribution focus) over windows where the
prediction is correct, take the best segment of the best 3 videos, render them (top 20% of attribution shown),
and join them into xai_videos/lesion_demo/lesion_demo.mp4 (+ one still per segment).
Usage: python lesion_demo.py"""
import csv, importlib.util, os, subprocess
import numpy as np, torch
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py")
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda")
v5.RUN_TAG = "clean"
meta = v5.MODEL_REGISTRY[next(d for d in v5.MODEL_REGISTRY if d.startswith("GViT-v2"))]
pl = v5.load_checkpoint_payload(v5.get_checkpoint_paths(meta, mode="2DT")[0])
classes = list(pl["classes"])
m = v5.UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(classes), is_gvit=2, pretrained=False)
m.load_state_dict(pl["state_dict"], strict=False); m = m.to(dev).eval()
LESION = ("polyps", "dyed-lifted-polyps", "ulcerative-colitis")
rows = [r for r in csv.DictReader(open("hyperkvasir-clips/video_split_manifest.csv", newline=""))
        if r["split"].strip() == "test" and r["class"] in LESION]
cands = []
for r in rows:
    vid = os.path.join("hyper-kvasir-sample", r["class"], r["video"] + ".avi")
    recs = v5.run_video_xai(m, classes, vid, dev, max_seconds=600, every=10, explainer="gtok", model_name="GViT")
    y = classes.index(r["class"])
    best = None
    for i in range(len(recs)):
        seg = [x for x in recs if recs[i]["t"] <= x["t"] < recs[i]["t"] + 10]
        ok = [x for x in seg if x["pred"] == y]
        if len(seg) < 10 or len(ok) < 0.8 * len(seg):
            continue
        s = float(np.mean([x["probs"][y] for x in ok]) * np.mean([x["focus"] for x in ok]))
        if best is None or s > best[0]:
            best = (s, recs[i]["t"], float(np.mean([x["probs"][y] for x in ok])), float(np.mean([x["focus"] for x in ok])))
    print(f"{r['class']:<20} {r['video'][:8]} windows {len(recs)} best {best}", flush=True)
    if best:
        cands.append((best[0], r["class"], r["video"], vid, best[1], best[2], best[3]))
cands.sort(reverse=True)
picked, used = [], set()
for c in cands:                      # best 3, at most 2 per class
    if sum(p[1] == c[1] for p in picked) < 2:
        picked.append(c)
    if len(picked) == 3:
        break
out = "xai_videos/lesion_demo"; os.makedirs(out, exist_ok=True)
parts = []
for k, (s, cls, v, vid, t0, p, f) in enumerate(picked):
    part = f"{out}/part{k}.mp4"
    recs = v5.run_video_xai(m, classes, vid, dev, start_s=max(0.0, t0 - 2.7), max_seconds=10, every=3, explainer="gtok",
                            model_name="GViT", out_mp4=part + ".raw.mp4", show_top=0.2)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", part + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "21", part], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "4", "-i", part, "-frames:v", "1", f"{out}/still{k}.png"], check=True)
    parts.append(part)
    print(f"PICKED {k}: {cls} {v[:8]} t={t0:.1f}s p(true)={p:.2f} focus={f:.2f}", flush=True)
with open(f"{out}/list.txt", "w") as fh:
    fh.write("".join(f"file '{os.path.basename(x)}'\n" for x in parts))
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{out}/list.txt", "-c", "copy",
                f"{out}/lesion_demo.mp4"], check=True)
print("DONE", f"{out}/lesion_demo.mp4")
