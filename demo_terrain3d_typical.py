"""3D terrain demo: each explanation map drawn as a landscape (height = importance), Grad-CAM (smoothed) vs GViT, strong REAL-Colon clip.
Meter = flicker (mean |map_t - map_t-1| on tissue), the same metric tested on 144 segments."""
import glob, subprocess, os, numpy as np, cv2
D = dict(np.load(sorted(glob.glob("realcolon_demo5/maps_typical_*.npz"))[0])); N = len(D["raw"])
fl = {k: np.r_[0, [np.abs(D[k][i] - D[k][i - 1])[D["tis"][i] & D["tis"][i - 1]].mean() for i in range(1, N)]] for k in ("gc", "gv")}
fps = float(min(8, max(4, N / 26))); EXTRA = 32; W, H, G = 1340, 760, 36
NAME = {"gc": "Grad-CAM (smoothed)", "gv": "GViT built-in"}; COL = {"gc": (40, 110, 230), "gv": (235, 120, 20)}
LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, ::-1]

def put(img, txt, x, y, s=0.55, col=(30, 30, 30), bg=None, th=1):
    (tw, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, th)
    if bg is not None: cv2.rectangle(img, (x - 5, y - h - 7), (x + tw + 5, y + 7), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)

gx, gy = np.meshgrid(np.linspace(-1, 1, G), np.linspace(-1, 1, G))
def terrain(img, m, tis, ang, cx, cy, sc):
    z = cv2.resize(m * tis, (G, G), interpolation=cv2.INTER_AREA)
    ca, sa = np.cos(ang), np.sin(ang); X = ca * gx - sa * gy; Y = sa * gx + ca * gy
    tl = 0.95; sx = cx + sc * X; sy = cy + sc * (np.cos(tl) * Y) - sc * 0.9 * z; dep = Y
    quads = [(dep[i:i + 2, j:j + 2].mean(), i, j) for i in range(G - 1) for j in range(G - 1)]
    for _, i, j in sorted(quads):
        pts = np.array([[sx[i, j], sy[i, j]], [sx[i, j + 1], sy[i, j + 1]], [sx[i + 1, j + 1], sy[i + 1, j + 1]], [sx[i + 1, j], sy[i + 1, j]]], np.int32)
        c = LUT[int(255 * min(z[i:i + 2, j:j + 2].mean(), 1))]; cv2.fillConvexPoly(img, pts, tuple(int(v) for v in c), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (60, 60, 70), 1, cv2.LINE_AA)

frames = []; ym = max(fl["gc"].max(), fl["gv"].max())
for f in range(N + EXTRA):
    i = min(f, N - 1); ang = 0.6 + 0.5 * np.sin(2 * np.pi * f / (N + EXTRA))
    img = np.full((H, W, 3), 247, np.uint8)
    put(img, "Each explanation as a 3D landscape: height = how important the model thinks that spot is", 14, 30, 0.65, (30, 30, 30), None, 2)
    put(img, "Steady explanation = landscape changes little from frame to frame.   REAL-Colon test video, typical case (median GViT advantage), equal smoothing", 14, 56, 0.5, (90, 95, 105))
    for c, k in enumerate(("gc", "gv")):
        x0 = 20 + c * 665
        terrain(img, D[k][i], D["tis"][i].astype(np.float32), ang, x0 + 330, 360, 215)
        put(img, NAME[k], x0 + 10, 100, 0.7, (255, 255, 255), COL[k], 2)
        inset = cv2.resize(D["raw"][i], (130, 130)); img[80:210, x0 + 500:x0 + 630] = inset; cv2.rectangle(img, (x0 + 500, 80), (x0 + 630, 210), (120, 120, 120), 1)
        v = fl[k][i]; avg = fl[k][1:i + 1].mean() if i else 0
        put(img, "change since last frame", x0 + 10, 612, 0.55)
        cv2.rectangle(img, (x0 + 230, 598), (x0 + 630, 618), (225, 225, 230), -1)
        cv2.rectangle(img, (x0 + 230, 598), (x0 + 230 + int(400 * min(v / ym, 1)), 618), COL[k], -1)
        put(img, f"average change so far: {avg:.3f}", x0 + 10, 650, 0.65, COL[k], None, 2)
    put(img, "Measured on all 144 REAL-Colon test segments: GViT changes 13% less per frame (flicker 0.076 vs 0.087), hotspot jumps 26% smaller, p < 0.001",
        14, H - 24, 0.58, (200, 90, 20), None, 2)
    frames.append(img)
fn = "demo_terrain_3d_typical.mp4"; vw = cv2.VideoWriter(fn + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
for fr in frames: vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", fn + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", fn]); os.remove(fn + ".raw.mp4")
print("frames", len(frames), "sec", len(frames) / fps, "avg flicker gc", fl["gc"][1:].mean(), "gv", fl["gv"][1:].mean())
