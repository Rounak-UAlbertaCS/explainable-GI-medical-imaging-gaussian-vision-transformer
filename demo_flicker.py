"""Flicker demo from saved maps: Input | Grad-CAM raw | Grad-CAM smoothed | GViT; running-average flicker graph;
footer = measured result on 144 REAL-Colon segments. One video per saved clip (typical, strong)."""
import glob, json, os, subprocess, numpy as np, cv2
st = json.load(open("realcolon_ext/stats.json")); S = st["summary"]; P = {(t[0], t[1]): t[4] for t in st["tests"]}
g_, c_ = S["gvit_ema"]["flicker"], S["gradcam_ema"]["flicker"]; pv = P[("gvit_ema vs gradcam_ema", "flicker")]
over = lambda f, m: (0.55 * f + 0.45 * cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
C = [("gcr", "Grad-CAM (raw, post-hoc)", (220, 60, 60)), ("gc", "Grad-CAM (smoothed)", (0, 150, 255)), ("gv", "GViT built-in", (255, 140, 0))]
def put(img, txt, y, col):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(img, (2, y - h - 5), (10 + w, y + 5), (20, 20, 20), -1); cv2.putText(img, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
for npz in sorted(glob.glob("realcolon_demo5/maps_*.npz")):
    D = dict(np.load(npz)); n = len(D["raw"]); lab = os.path.basename(npz).split("_")[1]
    fl = {k: [0.0] + [float(np.abs(D[k][i] - D[k][i - 1])[D["tis"][i] & D["tis"][i - 1]].mean()) for i in range(1, n)] for k, _, _ in C}
    ra = {k: [float(np.mean(v[1:j + 1])) if j else 0.0 for j in range(n)] for k, v in fl.items()}
    top = max(max(v[5:]) for v in ra.values()) * 1.15; out = []
    for i in range(n):
        cnt, _ = cv2.findContours(D["msk"][i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        p0 = D["raw"][i].copy(); cv2.drawContours(p0, cnt, -1, (0, 255, 0), 1); put(p0, "Input + polyp box", 20, (255, 255, 255)); ps = [p0]
        for k, t, col in C:
            q = over(D["raw"][i], D[k][i]); cv2.drawContours(q, cnt, -1, (0, 255, 0), 1); put(q, t, 20, col); put(q, f"avg flicker {ra[k][i]:.3f}", 214, col); ps.append(q)
        g = np.full((150, 896, 3), 255, np.uint8)
        for k, t, col in C:
            pts = [(int(10 + j * 876 / (n - 1)), int(142 - 125 * min(ra[k][j], top) / top)) for j in range(1, i + 1)]
            for a, b in zip(pts, pts[1:]):
                cv2.line(g, a, b, col, 3, cv2.LINE_AA)
        cv2.putText(g, "average flicker so far (lower = steadier)", (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
        hdr = np.full((34, 896, 3), 245, np.uint8)
        cv2.putText(hdr, f"REAL-Colon test video ({lab} case) | all maps on the same video, smoothing at equal strength", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        ft = np.full((44, 896, 3), 255, np.uint8)
        cv2.putText(ft, f"Measured on 144 REAL-Colon segments: GViT {g_:.3f} vs Grad-CAM {c_:.3f} ({100 * (1 - g_ / c_):.0f}% lower, p<0.001)" if pv < 0.001 else "", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 90, 0), 2, cv2.LINE_AA)
        out.append(np.vstack([hdr, np.hstack(ps), g, ft]))
    path = f"realcolon_demo5/demo_flicker_{lab}.mp4"; h, w = out[0].shape[:2]; fps = max(4, min(6, n / 32))
    vw = cv2.VideoWriter(path + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in out:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]); os.remove(path + ".raw.mp4")
    print(lab, "seconds %.1f" % (n / fps), " ".join(f"{k}={ra[k][-1]:.3f}" for k in ra))
