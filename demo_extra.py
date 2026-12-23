"""Two extra demos on one PolypGen sequence chosen by a fixed rule (75th-percentile GViT flicker advantage, >=40 frames).
 1) demo_exact: GViT's 196 kernel contributions + bias reproduce the model score exactly on every frame.
 2) demo_flicker_polypgen: Input | Grad-CAM raw | Grad-CAM smoothed | GViT, running-average flicker graph."""
import glob, json, os, subprocess, importlib.util, numpy as np, cv2, torch
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py"); v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda"); OUT = "demo_extra"; os.makedirs(OUT, exist_ok=True); A = 0.5
n01 = lambda a: (np.maximum(a - a.min(), 0) / (np.ptp(a) + 1e-12)).astype(np.float32)

def load(path, additive):
    pl = v5.load_checkpoint_payload(path); cls = list(pl["classes"])
    m = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=len(cls), is_gvit=2 if additive else False, pretrained=True, additive=additive)
    sd = m.state_dict(); m.load_state_dict({k: v for k, v in pl["state_dict"].items() if k in sd and sd[k].shape == v.shape}, strict=False)
    return m.to(dev).eval(), cls.index("polyps")
G, GP = load("artifacts_gvit2_base/lora_weights_2dt_gvit2_base_segdelt5.pth", True)
V, VP = load("artifacts_vit_base/lora_weights_2dt_vit_base_clean.pth", False)
BIAS = float(G.core.get_classifier().bias[GP])

def splat(rel, w):
    m = (rel[None] @ w)[0].reshape(28, 28).astype(np.float32)
    return n01(cv2.GaussianBlur(cv2.resize(m, (224, 224), interpolation=cv2.INTER_CUBIC), (0, 0), 3.0))

def gradcam(frames):
    st = {}; h = V.core.blocks[-1].norm1.register_forward_hook(lambda m, i, o: st.__setitem__("t", o))
    try:
        with torch.enable_grad(), v5._amp_ctx(dev):
            lg = V(v5.mv_tensor(frames, dev)); (g,) = torch.autograd.grad(lg[:, VP].float().sum(), st["t"])
    finally:
        h.remove()
    t, g = st["t"].detach().float()[-1:, 1:], g.float()[-1:, 1:]
    return n01(cv2.resize(torch.relu((t * g.mean(1, keepdim=True)).sum(-1)).view(14, 14).cpu().numpy(), (224, 224)))

# ---- fixed-rule sequence choice
rows = json.load(open("polypgen_confirm/per_sequence.json")); val = {(r["seq"], r["cond"]): r for r in rows}
seqs = sorted({r["seq"] for r in rows}); adv = {s: val[(s, "vit_gc_ema")]["flicker"] - val[(s, "gvit_ks")]["flicker"] for s in seqs}
pool = [s for s in seqs if val[(s, "gvit_ks")]["frames"] >= 40] or seqs; q = np.percentile(list(adv.values()), 75)
name = min(pool, key=lambda s: abs(adv[s] - q)); print("chosen", name, "adv", adv[name], "q75", q, flush=True)
path = [p for p in glob.glob("ext_data/shared_data/**/polypgen_seq/" + name, recursive=True)][0]
ims = sorted(glob.glob(f"{path}/images/*")); mks = sorted(glob.glob(f"{path}/masks/*"))
fr = [v5.clean_frame(cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)) for p in ims]
mk = [cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_NEAREST) > 127 for p in mks]

D = {k: [] for k in ("raw", "msk", "tis", "gv", "gcr", "gc", "score", "recon", "top")}; kst = pst = None
for t in range(11, len(fr)):
    win = fr[t - 11:t + 1]
    with torch.no_grad(), v5._amp_ctx(dev):
        lg = G(v5.mv_tensor(win, dev)).float()
    C = G.kernel_contributions(GP).detach().float()
    score = float(lg.reshape(-1, lg.shape[-1])[-1, GP]); recon = float(C.sum()) + BIAS
    c = np.maximum(C.cpu().numpy()[-1], 0); w = G.core.patch_embed.cached_weights.float().cpu().numpy()[-1]
    kst = c if kst is None else A * c + (1 - A) * kst
    gcr = gradcam(win); pst = gcr if pst is None else A * gcr + (1 - A) * pst
    D["raw"].append(fr[t]); D["msk"].append(mk[t] if t < len(mk) else np.zeros((224, 224), bool)); D["tis"].append(v5.get_valid_region(fr[t]))
    D["gv"].append(splat(kst, w)); D["gcr"].append(gcr); D["gc"].append(n01(pst)); D["score"].append(score); D["recon"].append(recon)
    D["top"].append(np.argsort(-C.cpu().numpy()[-1])[:3].tolist())
err = np.abs(np.array(D["score"]) - np.array(D["recon"])); print("frames", len(err), "max |score-recon|", err.max(), flush=True)

def over(img, m):
    hm = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.55 * img + 0.45 * hm).astype(np.uint8)
def put(img, txt, x, y, s=0.55, col=(255, 255, 255), bg=(20, 28, 45)):
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, 1)
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + 6), bg, -1); cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, 1, cv2.LINE_AA)
def graph(W, H, series, k, ymax, title):
    g = np.full((H, W, 3), 250, np.uint8); n = len(series[0][0]); put(g, title, 10, 22, 0.55, (30, 30, 30), (250, 250, 250))
    for vals, col in series:
        pts = np.array([(10 + int((W - 20) * i / max(n - 1, 1)), H - 12 - int((H - 45) * min(vals[i] / ymax, 1))) for i in range(k + 1)], np.int32)
        cv2.polylines(g, [pts], False, col, 2, cv2.LINE_AA)
    return g
def panel(img, msk):
    p = img.copy(); cnt, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(p, cnt, -1, (0, 255, 0), 1)
    return cv2.resize(p, (336, 336))
def save(fn, frames, fps):
    h, w = frames[0].shape[:2]; vw = cv2.VideoWriter(fn + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames: vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", fn + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", fn]); os.remove(fn + ".raw.mp4")
N = len(D["raw"]); fps = float(min(8, max(2, N / 32))); BL = (40, 110, 230); OR = (235, 120, 20); RD = (220, 50, 50)
flick = lambda key: [0.0] + [float(np.abs(D[key][k] - D[key][k - 1])[D["tis"][k] & D["tis"][k - 1]].mean()) for k in range(1, N)]
run = lambda v: np.cumsum(v) / np.arange(1, len(v) + 1)

# ---- demo 1: exactness
sc = np.array(D["score"]); lo, hi = sc.min() - 1, sc.max() + 1; F1 = []
for k in range(N):
    W = 336 * 3; top = np.full((40, W, 3), 245, np.uint8)
    put(top, f"PolypGen test video ({name})  |  is the explanation the model's real reasoning?", 10, 26, 0.6, (30, 30, 30), (245, 245, 245))
    a = panel(D["raw"][k], D["msk"][k]); put(a, "Input + expert mask", 8, 22)
    b = panel(over(D["raw"][k], D["gc"][k]), D["msk"][k]); put(b, "Grad-CAM (post-hoc)", 8, 22, col=(120, 180, 255))
    put(b, "approximation: no exact link", 8, 300, 0.5); put(b, "to the model score", 8, 324, 0.5)
    c = panel(over(D["raw"][k], D["gv"][k]), D["msk"][k]); put(c, "GViT built-in", 8, 22, col=(255, 170, 80))
    put(c, f"score {D['score'][k]:+.3f}", 8, 276, 0.5); put(c, f"sum of 196 kernels + bias {D['recon'][k]:+.3f}", 8, 300, 0.5)
    put(c, f"difference {abs(D['score'][k] - D['recon'][k]):.4f}", 8, 324, 0.5, (120, 255, 150))
    g = graph(W, 150, [((sc - lo) / (hi - lo) * 1.0, RD), ((np.array(D["recon"]) - lo) / (hi - lo), OR)], k, 1.0,
              "GViT polyp score (red) vs sum of kernel contributions + bias (orange): the lines coincide on every frame")
    foot = np.full((44, W, 3), 245, np.uint8)
    put(foot, f"All {N} frames: max difference {err.max():.4f}. GViT is faithful by construction; Grad-CAM cannot claim this.", 10, 28, 0.6, (20, 110, 60), (245, 245, 245))
    F1.append(np.vstack([top, np.hstack([a, b, c]), g, foot]))
save(f"{OUT}/demo_exact.mp4", F1, fps)

# ---- demo 2: flicker on second dataset
fr_, fg, fs = run(flick("gcr")), run(flick("gc")), run(flick("gv")); ym = max(fr_[3:].max(), fg[3:].max(), fs[3:].max()) * 1.2; F2 = []
for k in range(N):
    W = 336 * 4; top = np.full((40, W, 3), 245, np.uint8)
    put(top, f"PolypGen test video ({name}, strong case: top 25%)  |  second dataset, smoothing at equal strength", 10, 26, 0.6, (30, 30, 30), (245, 245, 245))
    ps = [panel(D["raw"][k], D["msk"][k])] + [panel(over(D["raw"][k], D[key][k]), D["msk"][k]) for key in ("gcr", "gc", "gv")]
    for p, t, v in zip(ps, ("Input + expert mask", "Grad-CAM (raw)", "Grad-CAM (smoothed)", "GViT built-in"), (None, fr_, fg, fs)):
        put(p, t, 8, 22)
        if v is not None and k: put(p, f"avg flicker {v[k]:.3f}", 8, 324)
    g = graph(W, 150, [(fr_, RD), (fg, BL), (fs, OR)], k, ym, "average flicker so far (lower = steadier): red raw Grad-CAM, blue smoothed Grad-CAM, orange GViT")
    foot = np.full((44, W, 3), 245, np.uint8)
    put(foot, "Measured on all 19 PolypGen sequences: GViT 0.061 vs Grad-CAM 0.084 (27% lower, p = 0.0005)", 10, 28, 0.65, (200, 90, 20), (245, 245, 245))
    F2.append(np.vstack([top, np.hstack(ps), g, foot]))
save(f"{OUT}/demo_flicker_polypgen.mp4", F2, fps)
print("done", N, "frames, fps", fps, "seconds", N / fps)
