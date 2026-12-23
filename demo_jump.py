"""Demo C: live hotspot-jump meter on the typical REAL-Colon clip (saved maps, smoothed equally). Per frame: how far
each method's hotspot moved (px); running mean on each panel; graph underneath; footer = measured result on 144 segments."""
import glob, json, os, subprocess, numpy as np, cv2
D = dict(np.load(sorted(glob.glob("realcolon_demo5/maps_typical_*.npz"))[0]));   # decompress once
st = json.load(open("realcolon_ext/stats.json"))
S = st["summary"]; p = {(t[0], t[1]): t[4] for t in st["tests"]}
g_, c_ = S["gvit_ema"]["jump_px"], S["gradcam_ema"]["jump_px"]; pv = p[("gvit_ema vs gradcam_ema", "jump_px")]
over = lambda f, m: (0.55 * f + 0.45 * cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
C = [("gc", "Grad-CAM (smoothed)", (0, 120, 255)), ("gv", "GViT built-in", (255, 140, 0))]
pk = {k: [np.unravel_index(int(np.argmax(D[k][i] * D["tis"][i])), (224, 224)) for i in range(len(D["raw"]))] for k, _, _ in C}
jm = {k: [0.0] + [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(v, v[1:])] for k, v in pk.items()}
ra = {k: [float(np.mean(v[1:j + 1])) if j else 0.0 for j in range(len(v))] for k, v in jm.items()}   # running average
top = max(max(v[5:]) for v in ra.values()) * 1.15; out = []
for i in range(len(D["raw"])):
    cnt, _ = cv2.findContours(D["msk"][i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); ps = []
    for k, lab, col in C:
        q = over(D["raw"][i], D[k][i]); cv2.drawContours(q, cnt, -1, (0, 255, 0), 1)
        cv2.putText(q, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        cv2.putText(q, f"avg jump {np.mean(jm[k][1:i + 1]) if i else 0:.0f} px", (6, 212), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA); ps.append(q)
    g = np.full((150, 448, 3), 255, np.uint8)
    for k, lab, col in C:
        pts = [(int(8 + j * 432 / (len(D["raw"]) - 1)), int(142 - 125 * min(ra[k][j], top) / top)) for j in range(1, i + 1)]
        for a, b in zip(pts, pts[1:]):
            cv2.line(g, a, b, col, 2, cv2.LINE_AA)
    cv2.putText(g, "average hotspot jump so far, px (lower = steadier)", (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
    hdr = np.full((34, 448, 3), 245, np.uint8); cv2.putText(hdr, "How far does the explanation's hotspot jump each frame?", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (30, 30, 30), 1, cv2.LINE_AA)
    ft = np.full((60, 448, 3), 255, np.uint8)
    cv2.putText(ft, "Measured on 144 REAL-Colon test segments:", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(ft, f"GViT {g_:.0f} px vs Grad-CAM {c_:.0f} px  ({100 * (1 - g_ / c_):.0f}% smaller, p<0.001)" if pv < 0.001 else f"GViT {g_:.0f} vs {c_:.0f} px", (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 90, 0), 2, cv2.LINE_AA)
    out.append(np.vstack([hdr, np.hstack(ps), g, ft]))
path = "realcolon_demo5/demo_jump_meter.mp4"; h, w = out[0].shape[:2]; fps = max(4, min(6, len(out) / 32))
vw = cv2.VideoWriter(path + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
for f in out:
    vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]); os.remove(path + ".raw.mp4")
print("seconds", len(out) / fps, "clip avg jump gvit %.1f gradcam %.1f" % (np.mean(jm["gv"]), np.mean(jm["gc"])))
