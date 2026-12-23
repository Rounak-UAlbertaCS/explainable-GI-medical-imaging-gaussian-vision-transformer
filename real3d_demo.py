"""3D view of the live explanation on real REAL-Colon video. Depth: Depth-Anything-V2-Small (estimated, not measured).
Explanations: the validated video models (saved maps). Per frame a 112x112 surface mesh of the colon wall, painted with
Grad-CAM (smoothed) | GViT; slowly orbiting camera. Hotspot positions are lifted to 3D and kept as a trail; the spread
(mean distance to their centroid, in depth-normalised units) is printed (descriptive). Key-frame meshes exported as .ply."""
import glob, os, subprocess, sys
import numpy as np, cv2, torch
from transformers import AutoModelForDepthEstimation
dev = torch.device("cuda"); DA = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(dev).eval()
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225]); N = 112


def depth(im):
    x = torch.tensor(((cv2.resize(im, (518, 518)) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        d = DA(pixel_values=x).predicted_depth[0].cpu().numpy()            # relative inverse depth (bigger = nearer)
    d = cv2.resize(d, (N, N)); d = (d - d.min()) / (np.ptp(d) + 1e-6)
    return 1.0 - 0.6 * d                                                 # distance 0.4 (near) .. 1.0 (far)


def verts(z):
    u, v = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N))
    return np.stack([u * z, v * z, z], -1)                              # pinhole back-projection


def render(P, col, ang, S=448):
    a, b = np.radians(ang), np.radians(18)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    q = (P.reshape(-1, 3) - [0, 0, 0.7]) @ R.T; q[:, 2] += 1.6
    x = (q[:, 0] / q[:, 2] * 1.3 * S / 2 + S / 2).astype(int); y = (q[:, 1] / q[:, 2] * 1.3 * S / 2 + S / 2).astype(int)
    img = np.full((S, S, 3), 255, np.uint8); zb = np.full((S, S), np.inf); c = col.reshape(-1, 3)
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            xx, yy = np.clip(x + dx, 0, S - 1), np.clip(y + dy, 0, S - 1); o = np.argsort(-q[:, 2])
            for i in np.array_split(o, 1):
                m = q[i, 2] < zb[yy[i], xx[i]]; zb[yy[i][m], xx[i][m]] = q[i, 2][m]; img[yy[i][m], xx[i][m]] = c[i][m]
    return img, (lambda p: ((p - [0, 0, 0.7]) @ R.T + [0, 0, 1.6]))


def ply(path, P, col):
    v = P.reshape(-1, 3); c = col.reshape(-1, 3); f = []
    for i in range(N - 1):
        for j in range(N - 1):
            k = i * N + j; f += [(k, k + 1, k + N), (k + 1, k + N + 1, k + N)]
    with open(path, "w") as fh:
        fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
        fh.writelines(f"{a:.4f} {-b:.4f} {-c_:.4f} {r} {g} {bb}\n" for (a, b, c_), (r, g, bb) in zip(v, c))
        fh.writelines(f"3 {a} {b} {c_}\n" for a, b, c_ in f)


over = lambda f, m: (0.5 * f + 0.5 * cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
for npz in sorted(glob.glob(sys.argv[1] + "/maps_*.npz")):
    D = np.load(npz); name = os.path.basename(npz)[5:-4]; out, trail = [], {"gc": [], "gv": []}
    for k in range(len(D["raw"])):
        im = D["raw"][k]; z = depth(im); P = verts(z); ms = cv2.resize(D["msk"][k].astype(np.uint8), (N, N)) > 0
        panels = []; ang = 25 * np.sin(2 * np.pi * k / 60)
        for key, lab in (("gc", "Grad-CAM (smoothed)"), ("gv", "GViT built-in")):
            m = D[key][k]; col = cv2.resize(over(im, m), (N, N), interpolation=cv2.INTER_AREA)
            e = ms & ~cv2.erode(ms.astype(np.uint8), np.ones((3, 3))).astype(bool); col[e] = (0, 255, 0)
            pk = np.unravel_index(int(np.argmax(cv2.resize(m * D["tis"][k], (N, N)))), (N, N)); trail[key].append(P[pk])
            img, proj = render(P, col, ang)
            cv2.putText(img, lab, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA); panels.append(img)
            if k == len(D["raw"]) // 2:
                ply(f"{sys.argv[1]}/mesh_{key}_{name}.ply", P, col)
        hdr = np.full((36, 896, 3), 245, np.uint8)
        cv2.putText(hdr, "Real colonoscopy in 3D (depth estimated) | green = polyp box", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        out.append(np.vstack([hdr, np.hstack(panels)]))
    sp = {k_: float(np.linalg.norm(np.array(v) - np.mean(v, 0), axis=1).mean()) for k_, v in trail.items()}
    print(name, "3D hotspot spread  Grad-CAM %.3f  GViT %.3f" % (sp["gc"], sp["gv"]), flush=True)
    path = f"{sys.argv[1]}/demo3d_{name}.mp4"; vw = cv2.VideoWriter(path + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 6, (896, 484))
    for f in out:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]); os.remove(path + ".raw.mp4")
print("REAL3D DONE")
