"""Confirmatory test on PolypGen sequences (fresh multi-centre video, expert mask on every frame).
Pre-chosen (2026-12-11, before this data was used): GViT 'segdelt5' additive head, raw and kernel-space EMA (0.5),
vs ViT-Base Grad-CAM raw and pixel-space EMA (0.5). Target class 'polyps' for all. 12-frame window, consecutive frames.
Metrics per sequence: corr, jump_px, flicker (stability); pointing (peak inside mask) and in_mask (map mass inside
mask) on frames with a polyp; latency. Stats: unit = sequence, paired sign-flip permutation (20,000), Holm.
Demo videos: the 3 longest sequences (rule fixed in advance): frame+mask | ViT Grad-CAM (EMA) | GViT (kernel EMA).
"""
import glob, importlib.util, json, os, subprocess, sys, time
import numpy as np, cv2, torch
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py"); v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda"); ROOT = "ext_data/shared_data"; OUT = "polypgen_confirm"; os.makedirs(OUT, exist_ok=True)
SEQ = sorted(glob.glob(f"{ROOT}/**/polypgen_seq/seq*", recursive=True), key=lambda p: int(p.rsplit("seq", 1)[1]))
A = 0.5


def load(path, additive):
    pl = v5.load_checkpoint_payload(path); cls = list(pl["classes"])
    m = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=len(cls), is_gvit=2 if additive else False, pretrained=True, additive=additive)
    sd = m.state_dict(); m.load_state_dict({k: v for k, v in pl["state_dict"].items() if k in sd and sd[k].shape == v.shape}, strict=False)
    return m.to(dev).eval(), cls.index("polyps")


G, GP = load("artifacts_gvit2_base/lora_weights_2dt_gvit2_base_segdelt5.pth", True)
V, VP = load("artifacts_vit_base/lora_weights_2dt_vit_base_clean.pth", False)
n01 = lambda a: (np.maximum(a - a.min(), 0) / (np.ptp(a) + 1e-12)).astype(np.float32)


def gvit(frames):
    with torch.no_grad(), v5._amp_ctx(dev):
        G(v5.mv_tensor(frames, dev))
    c = G.kernel_contributions(GP).detach().float().cpu().numpy()[-1]
    w = G.core.patch_embed.cached_weights.float().cpu().numpy()[-1]
    return np.maximum(c, 0), w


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
    cam = torch.relu((t * g.mean(1, keepdim=True)).sum(-1)).view(14, 14).cpu().numpy()
    return n01(cv2.resize(cam, (224, 224), interpolation=cv2.INTER_LINEAR))


def metrics(maps, tis, masks):
    m14 = [cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA) for m in maps]
    corr = [np.corrcoef(m14[k - 1].ravel(), m14[k].ravel())[0, 1] for k in range(1, len(maps)) if m14[k].std() > 0 and m14[k - 1].std() > 0]
    pk = [np.unravel_index(int(np.argmax(m * t)), m.shape) for m, t in zip(maps, tis)]
    jump = [np.hypot(pk[k][0] - pk[k - 1][0], pk[k][1] - pk[k - 1][1]) for k in range(1, len(pk))]
    fl = [np.abs(maps[k] - maps[k - 1])[tis[k] & tis[k - 1]].mean() for k in range(1, len(maps))]
    pos = [k for k in range(len(maps)) if masks[k].any()]
    point = [float(masks[k][pk[k]]) for k in pos]
    inm = [float((maps[k] * masks[k]).sum() / (maps[k].sum() + 1e-8)) for k in pos]
    f = lambda x: float(np.mean(x)) if len(x) else float("nan")
    return dict(corr=f(corr), jump_px=f(jump), flicker=f(fl), pointing=f(point), in_mask=f(inm))


CONDS = ["gvit_ks", "gvit_raw", "vit_gc", "vit_gc_ema"]
lengths = {s: len(glob.glob(f"{s}/images/*")) for s in SEQ}
demo = sorted(SEQ, key=lambda s: -lengths[s])[:3]
rows = []
for s in SEQ:
    ims = sorted(glob.glob(f"{s}/images/*")); mks = sorted(glob.glob(f"{s}/masks/*"))
    if len(ims) < 14:
        continue
    fr = [v5.clean_frame(cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)) for p in ims]
    mk = [cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_NEAREST) > 127 for p in mks]
    res = {c: [] for c in CONDS}; lat = {c: [] for c in CONDS}; tis, msk, raw_frames = [], [], []
    kst = pst = None
    for t in range(11, len(fr)):
        win = fr[t - 11:t + 1]; tis.append(v5.get_valid_region(fr[t])); msk.append(mk[t] if t < len(mk) else np.zeros((224, 224), bool)); raw_frames.append(fr[t])
        t0 = time.time(); rel, w = gvit(win); torch.cuda.synchronize(); tg = (time.time() - t0) * 1000
        res["gvit_raw"].append(splat(rel, w)); kst = rel if kst is None else A * rel + (1 - A) * kst
        res["gvit_ks"].append(splat(kst, w)); lat["gvit_raw"].append(tg); lat["gvit_ks"].append(tg)
        t0 = time.time(); gc = gradcam(win); torch.cuda.synchronize(); tv = (time.time() - t0) * 1000
        res["vit_gc"].append(gc); pst = gc if pst is None else A * gc + (1 - A) * pst
        res["vit_gc_ema"].append(n01(pst)); lat["vit_gc"].append(tv); lat["vit_gc_ema"].append(tv)
    name = os.path.basename(s)
    for c in CONDS:
        rows.append(dict(seq=name, cond=c, frames=len(tis), latency_ms=float(np.mean(lat[c])), **metrics(res[c], tis, msk)))
    print(name, len(tis), " ".join(f"{c}:corr={rows[-4 + i]['corr']:.2f},pt={rows[-4 + i]['pointing']:.2f}" for i, c in enumerate(CONDS)), flush=True)
    if s in demo:                                        # demo video: input+mask | ViT Grad-CAM (EMA) | GViT (kernel EMA)
        path = f"{OUT}/demo_{name}.mp4"; vw = cv2.VideoWriter(path + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 8, (672 * 2, 224 * 2 + 40))
        for k in range(len(tis)):
            def over(m):
                hm = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
                return (0.55 * raw_frames[k] + 0.45 * hm).astype(np.uint8)
            panels = [raw_frames[k].copy(), over(res["vit_gc_ema"][k]), over(res["gvit_ks"][k])]
            cnt, _ = cv2.findContours(msk[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for p in panels:
                cv2.drawContours(p, cnt, -1, (0, 255, 0), 1)
            img = cv2.resize(np.hstack(panels), (672 * 2, 224 * 2))
            bar = np.full((40, 672 * 2, 3), 245, np.uint8)
            for x, txt in ((10, "Input + expert mask (green)"), (458, "ViT + Grad-CAM (smoothed)"), (906, "GViT built-in (kernel-smoothed)")):
                cv2.putText(bar, txt, (x, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2, cv2.LINE_AA)
            vw.write(cv2.cvtColor(np.vstack([bar, img]), cv2.COLOR_RGB2BGR))
        vw.release()
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]); os.remove(path + ".raw.mp4")

json.dump(rows, open(f"{OUT}/per_sequence.json", "w"), indent=1)
rng = np.random.default_rng(0); out = {}
seqs = sorted({r["seq"] for r in rows}); val = {(r["seq"], r["cond"]): r for r in rows}
for c in CONDS:
    out[c] = {m: float(np.nanmean([val[(s, c)][m] for s in seqs])) for m in ("corr", "jump_px", "flicker", "pointing", "in_mask", "latency_ms")}
tests = []
for ref, other in (("gvit_ks", "vit_gc_ema"), ("gvit_raw", "vit_gc")):
    for m in ("corr", "jump_px", "flicker", "pointing", "in_mask"):
        d = np.array([val[(s, ref)][m] - val[(s, other)][m] for s in seqs]); d = d[~np.isnan(d)]
        p = float((np.abs((rng.choice([-1, 1], (20000, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
        tests.append([f"{ref} vs {other}", m, float(d.mean()), p])
order = np.argsort([t[3] for t in tests]); prev = 0
for r, i in enumerate(order):
    prev = max(prev, min(1, tests[i][3] * (len(tests) - r))); tests[i].append(prev)
json.dump({"n_sequences": len(seqs), "summary": out, "tests": tests}, open(f"{OUT}/stats.json", "w"), indent=1)
print("n sequences", len(seqs))
for c, d in out.items():
    print(f"{c:<11}", "  ".join(f"{k}={v:.3f}" for k, v in d.items()))
for t in tests:
    print(f"{t[0]:<22} {t[1]:<9} diff={t[2]:+.3f} p_holm={t[4]:.3g}")
print("CONFIRM DONE")
