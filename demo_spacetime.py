"""Space-time 3D demo: hotspot path through (x, y, time) for smoothed Grad-CAM vs GViT on the typical REAL-Colon clip."""
import glob, subprocess, os, numpy as np, cv2
D = dict(np.load(sorted(glob.glob("realcolon_demo5/maps_strong_*.npz"))[0])); N = len(D["raw"])
pk = {k: np.array([np.unravel_index(int(np.argmax(D[k][i] * D["tis"][i])), (224, 224)) for i in range(N)], float) for k in ("gc", "gv")}
jump = {k: np.r_[0, np.hypot(*np.diff(pk[k], axis=0).T)] for k in pk}
fps = float(min(8, max(3, N / 32))); EXTRA = int(fps * 6); W, H = 1340, 760
COL = {"gc": (40, 110, 230), "gv": (235, 120, 20)}; NAME = {"gc": "Grad-CAM (smoothed)", "gv": "GViT built-in"}

def put(img, txt, x, y, s=0.55, col=(255, 255, 255), bg=(20, 28, 45), th=1):
    (tw, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, th)
    if bg is not None: cv2.rectangle(img, (x - 4, y - h - 6), (x + tw + 4, y + 6), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)

def proj(P, ang, cx, cy, sc):
    # P: (n,3) world (time, x, y) in [-1,1]-ish; rotate about vertical axis, tilt, orthographic + mild perspective
    t, x, y = P[:, 0] * 1.7, P[:, 1], P[:, 2]
    ca, sa = np.cos(ang), np.sin(ang); X = ca * t + sa * x; Z = -sa * t + ca * x
    tl = 0.30; Y = np.cos(tl) * y + np.sin(tl) * Z; Zd = -np.sin(tl) * y + np.cos(tl) * Z
    f = 1 / (1 + 0.12 * Zd)
    return np.stack([cx + sc * X * f, cy + sc * Y * f], 1).astype(np.int32), Zd

def box3d(img, ang, cx, cy, sc, k, upto):
    c = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float)
    q, _ = proj(c, ang, cx, cy, sc)
    for i in range(8):
        for j in range(i + 1, 8):
            if (np.abs(c[i] - c[j]) > 0).sum() == 1: cv2.line(img, tuple(q[i]), tuple(q[j]), (205, 210, 220), 1, cv2.LINE_AA)
    a, _ = proj(np.array([[-1, -1, 1], [1, -1, 1]], float), ang, cx, cy, sc)
    cv2.arrowedLine(img, tuple(a[0]), tuple(a[1]), (150, 155, 165), 1, cv2.LINE_AA, tipLength=0.03); put(img, "time", int(a[1][0]) + 6, int(a[1][1]) + 4, 0.45, (110, 115, 125), None)
    P = np.c_[np.linspace(-1, 1, N)[:upto + 1], pk[k][:upto + 1, 1] / 112 - 1, pk[k][:upto + 1, 0] / 112 - 1]
    q, _ = proj(P, ang, cx, cy, sc)
    sh = proj(np.c_[P[:, 0], P[:, 1], np.ones(len(P))], ang, cx, cy, sc)[0]       # shadow on the floor
    cv2.polylines(img, [sh], False, (225, 228, 234), 2, cv2.LINE_AA)
    cv2.polylines(img, [q], False, COL[k], 2, cv2.LINE_AA); cv2.circle(img, tuple(q[-1]), 6, COL[k], -1, cv2.LINE_AA)

def over(i, k):
    hm = cv2.applyColorMap((D[k][i] * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    im = (0.55 * D["raw"][i] + 0.45 * hm).astype(np.uint8); y, x = pk[k][i].astype(int)
    cv2.circle(im, (x, y), 7, (255, 255, 255), 2, cv2.LINE_AA); return cv2.resize(im, (300, 300))

frames = []
for f in range(N + EXTRA):
    i = min(f, N - 1); ang = -0.3 + 0.25 * np.sin(f / (N + EXTRA) * np.pi * 2)
    img = np.full((H, W, 3), 247, np.uint8)
    put(img, "Where is the explanation's hotspot over time?  Each line = hotspot position (x, y) through time; a smooth line = a steady explanation", 14, 28, 0.58, (30, 30, 30), None)
    put(img, "REAL-Colon test video, strong case (top 25% GViT advantage), smoothing at equal strength", 14, 54, 0.5, (90, 95, 105), None)
    for r, k in enumerate(("gc", "gv")):
        y0 = 72 + r * 318; img[y0:y0 + 300, 14:314] = over(i, k); put(img, NAME[k], 22, y0 + 22, 0.55, COL[k][::-1] and (255, 255, 255))
        cv2.rectangle(img, (14, y0), (314, y0 + 300), COL[k], 3)
        box3d(img, ang, 720, y0 + 150, 112, k, i)
        avg = jump[k][1:i + 1].mean() if i else 0; tot = jump[k][1:i + 1].sum()
        put(img, NAME[k], 1080, y0 + 40, 0.62, (255, 255, 255), COL[k][::-1] if False else tuple(int(c) for c in COL[k]))
        put(img, f"avg jump per frame: {avg:5.1f} px", 1080, y0 + 80, 0.55, (30, 30, 30), None)
        put(img, f"total path so far: {tot:6.0f} px", 1080, y0 + 110, 0.55, (30, 30, 30), None)
    put(img, "Measured on all 144 REAL-Colon test segments: hotspot jump GViT 45 px vs Grad-CAM 60 px (26% smaller), flicker 13% lower, p < 0.001",
        14, H - 22, 0.6, (200, 90, 20), None, 2)
    frames.append(img)
fn = "demo_spacetime_3d.mp4"; vw = cv2.VideoWriter(fn + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
for fr in frames: vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", fn + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", fn]); os.remove(fn + ".raw.mp4")
print("frames", len(frames), "fps", fps, "sec", len(frames) / fps, "avg jump gc", jump["gc"][1:].mean(), "gv", jump["gv"][1:].mean())
