"""Demo A: live robustness. Typical REAL-Colon clip; every ~8 s a different small disturbance is applied (noise,
brightness, blur, JPEG). Per frame both methods explain the clean and the disturbed window; meter = correlation
(14x14) between the two maps (1 = unchanged). Footer: the measured result over 107 chunks (rt_bench/stats.json)."""
import json, sys, numpy as np, cv2, subprocess, os
sys.argv = ["x"]; exec(open("rt_bench.py").read().split("frames = []")[0])
dev = torch.device("cuda"); M = methods(dev); rng = np.random.default_rng(0)
import glob
frames = []                                                             # same chunks as rt_bench.py
for d in sorted(glob.glob("ext_data/real-colon/*_frames_sel")):
    fs = sorted(glob.glob(f"{d}/*.jpg"), key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    frames += [fs[i:i + 200] for i in range(0, len(fs) - 199, 200)]
R = json.load(open("rt_bench/robust_rows.json")); adv = {}
for r in R:
    if r["metric"] == "corr":
        adv.setdefault(r["chunk"], []).append(r["value"] if r["method"] == "gvit" else -r["value"])
order = sorted(adv, key=lambda c: -np.nansum(adv[c])); CH = order[len(order) // 4]   # fixed rule: top-25 % chunk
print("chunk", CH, "advantage", np.nansum(adv[CH]) / 4, flush=True)
rd = lambda p: v5.clean_frame(cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA))
raw = [rd(p) for p in frames[CH]]
def jpeg(im, q=30):
    ok, b = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.cvtColor(cv2.imdecode(b, 1), cv2.COLOR_BGR2RGB)
PERT = [("noise", lambda im: np.clip(im + rng.normal(0, 0.03 * 255, im.shape), 0, 255).astype(np.uint8)),
        ("brightness +15%", lambda im: np.clip(im.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)),
        ("slight blur", lambda im: cv2.GaussianBlur(im, (0, 0), 1.5)), ("JPEG compression", jpeg)]
T = {(t[0], t[1]): t for t in json.load(open("rt_bench/stats.json"))["tests"]}; a = T[("all", "corr")]
over = lambda f, m: (0.55 * f + 0.45 * cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
c14 = lambda m: cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA).ravel()
hist = {"gradcam": [], "gvit": []}; out = []; steps = list(range(66, len(raw)))
for i, k in enumerate(steps):
    name, pf = PERT[(i * len(PERT)) // len(steps)]
    w = raw[k - 66:k + 1:6]; wp = [pf(im) for im in w]; panels = [wp[-1].copy()]
    for mth, lab, col in (("gradcam", "Grad-CAM", (0, 170, 255)), ("gvit", "GViT built-in", (255, 140, 0))):
        m0, _ = M[mth](w); m1, _ = M[mth](wp); c = float(np.corrcoef(c14(m0), c14(m1))[0, 1]); hist[mth].append(c)
        p = over(wp[-1], m1); cv2.putText(p, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        cv2.rectangle(p, (6, 200), (6 + int(210 * max(c, 0)), 216), col, -1); cv2.putText(p, f"same as clean: {np.mean(hist[mth]):.2f}", (8, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(p)
    cv2.putText(panels[0], f"disturbance: {name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    hdr = np.full((36, 672, 3), 245, np.uint8); cv2.putText(hdr, "Robustness (strong case, top 25%): does the map stay the same when the image is disturbed?", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (30, 30, 30), 1, cv2.LINE_AA)
    ft = np.full((70, 672, 3), 255, np.uint8)
    cv2.putText(ft, f"Measured on 107 REAL-Colon test chunks x 4 disturbances:", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(ft, f"map unchanged (corr)  GViT {a[2]:.2f}  vs  Grad-CAM {a[3]:.2f}   (p < 0.001)", (8, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 90, 0), 2, cv2.LINE_AA)
    out.append(np.vstack([hdr, np.hstack(panels), ft]))
path = "realcolon_demo5/demo_robustness.mp4"; vw = cv2.VideoWriter(path + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4, (672, 330))
for f in out:
    vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]); os.remove(path + ".raw.mp4")
print("frames", len(out), "seconds", len(out) / 4, "clip means gvit %.2f gradcam %.2f" % (np.mean(hist["gvit"]), np.mean(hist["gradcam"])))
