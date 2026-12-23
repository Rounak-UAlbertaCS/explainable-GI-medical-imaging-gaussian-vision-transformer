"""Two more demos from saved maps: (1) dwell map = where each method's hotspot pointed over the clip (strong clip);
(2) similarity gauge = 14x14 correlation of consecutive maps (typical clip). Same metrics as the 144-segment test."""
import glob, subprocess, os, numpy as np, cv2
W, H = 1340, 760; COL = {"gc": (40, 110, 230), "gv": (235, 120, 20)}; NAME = {"gc": "Grad-CAM (smoothed)", "gv": "GViT built-in"}
def put(img, txt, x, y, s=0.55, col=(30, 30, 30), bg=None, th=1):
    (tw, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, th)
    if bg is not None: cv2.rectangle(img, (x - 5, y - h - 7), (x + tw + 5, y + 7), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)
def save(fn, frames, fps):
    vw = cv2.VideoWriter(fn + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames: vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", fn + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", fn]); os.remove(fn + ".raw.mp4")
def over(img, m):
    hm = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]; return (0.55 * img + 0.45 * hm).astype(np.uint8)
load = lambda tag: dict(np.load(sorted(glob.glob(f"realcolon_demo5/maps_{tag}_*.npz"))[0]))

# ---- 1. dwell map (strong clip)
D = load("strong"); N = len(D["raw"]); fps = float(min(8, max(3, N / 30)))
pk = {k: [np.unravel_index(int(np.argmax(D[k][i] * D["tis"][i])), (224, 224)) for i in range(N)] for k in ("gc", "gv")}
acc = {k: np.zeros((224, 224), np.float32) for k in pk}; F = []
for f in range(N + int(fps * 4)):
    i = min(f, N - 1); img = np.full((H, W, 3), 247, np.uint8)
    put(img, "Where did each explanation point during the whole video?", 20, 34, 0.8, (20, 33, 61), None, 2)
    put(img, "Each frame adds a dot at the map's hottest spot. One tight cloud = steady focus; dots everywhere = wandering.  REAL-Colon, strong case (top 25%)", 20, 62, 0.5, (90, 95, 105))
    for c, k in enumerate(("gc", "gv")):
        if f < N: acc[k][pk[k][i]] += 1
        x0 = 20 + c * 665; base = (D["raw"][i] * 0.35 + 160).astype(np.uint8)
        dm = cv2.GaussianBlur(acc[k], (0, 0), 6); dm = dm / (dm.max() + 1e-9)
        pan = cv2.resize(over(base, dm) if acc[k].sum() else base, (440, 440))
        for (y, x) in pk[k][:i + 1]: cv2.circle(pan, (int(x * 440 / 224), int(y * 440 / 224)), 3, (255, 255, 255), -1)
        y, x = pk[k][i]; cv2.circle(pan, (int(x * 440 / 224), int(y * 440 / 224)), 9, COL[k], 3)
        img[100:540, x0:x0 + 440] = pan; cv2.rectangle(img, (x0, 100), (x0 + 440, 540), COL[k], 3); put(img, NAME[k], x0 + 10, 126, 0.65, (255, 255, 255), COL[k], 2)
        pts = np.array(pk[k][:i + 1], float); spread = float(np.sqrt(pts.var(0).sum())) if i else 0
        jump = float(np.mean(np.hypot(*np.diff(pts, axis=0).T))) if i else 0
        put(img, f"spread of focus: {spread:5.1f} px", x0 + 10, 580, 0.7, COL[k], None, 2); put(img, f"avg jump per frame: {jump:5.1f} px", x0 + 10, 620, 0.7, COL[k], None, 2)
    put(img, "Measured on all 144 REAL-Colon test segments: GViT's hotspot jumps 26% less (45 vs 60 px), p < 0.001", 20, H - 60, 0.62, (200, 90, 20), None, 2)
    F.append(img)
save("demo_dwell_map.mp4", F, fps); print("dwell", len(F) / fps, "s")

# ---- 2. similarity gauge (typical clip)
D = load("typical"); N = len(D["raw"]); fps = float(min(8, max(3, N / 30)))
m14 = {k: [cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA).ravel() for m in D[k]] for k in ("gc", "gv")}
cor = {k: np.r_[np.nan, [np.corrcoef(v[i - 1], v[i])[0, 1] for i in range(1, N)]] for k, v in m14.items()}
print("typical corr gc", np.nanmean(cor["gc"]), "gv", np.nanmean(cor["gv"])); F = []
def gauge(img, cx, cy, val, col):
    cv2.ellipse(img, (cx, cy), (150, 150), 0, 180, 360, (225, 225, 230), 26, cv2.LINE_AA); put(img, "0.8", cx - 165, cy + 35, 0.5); put(img, "1.0", cx + 140, cy + 35, 0.5)
    cv2.ellipse(img, (cx, cy), (150, 150), 0, 180, 180 + 180 * max(min((val - 0.8) / 0.2, 1), 0), col, 26, cv2.LINE_AA)
for f in range(N + int(fps * 4)):
    i = min(f, N - 1); img = np.full((H, W, 3), 247, np.uint8)
    put(img, "How similar is each explanation to the one a moment ago?", 20, 34, 0.8, (20, 33, 61), None, 2)
    put(img, "Gauge (scale 0.8 to 1.0) = similarity of consecutive maps (1 = identical). Higher = steadier.  REAL-Colon, typical case (median GViT advantage), equal smoothing", 20, 62, 0.5, (90, 95, 105))
    for c, k in enumerate(("gc", "gv")):
        x0 = 20 + c * 665; img[100:400, x0:x0 + 300] = cv2.resize(over(D["raw"][i], D[k][i]), (300, 300))
        cv2.rectangle(img, (x0, 100), (x0 + 300, 400), COL[k], 3); put(img, NAME[k], x0 + 10, 126, 0.6, (255, 255, 255), COL[k], 2)
        now = cor[k][i] if i else 0; avg = np.nanmean(cor[k][1:i + 1]) if i else 0
        gauge(img, x0 + 480, 330, avg, COL[k]); put(img, f"{avg:.3f}", x0 + 430, 320, 1.2, COL[k], None, 3); put(img, "average similarity so far", x0 + 375, 365, 0.55)
        put(img, f"this frame: {now:.3f}", x0 + 420, 400, 0.55, (90, 95, 105))
    put(img, "Measured on all 144 REAL-Colon test segments: similarity GViT 0.896 vs Grad-CAM 0.838 (p < 0.001)", 20, H - 60, 0.62, (200, 90, 20), None, 2)
    F.append(img)
save("demo_similarity_gauge.mp4", F, fps); print("gauge", len(F) / fps, "s")
