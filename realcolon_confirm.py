"""Confirmatory test on REAL-Colon (fresh, 4 clinical studies, polyp boxes on every frame). Rules fixed in advance:
videos = ext_data/real-colon/CHOSEN.json (2 per study); per video the first 3 runs of >= 30 consecutive frames with
a polyp box (gaps <= 2), each capped at 150 frames; 12-frame window spaced 6 frames (as HyperKvasir), one explanation
every 3 frames; boxes act as the lesion mask. Models: --gvit name=checkpoint (additive head, raw + kernel EMA 0.5)
vs ViT-Base Grad-CAM raw + pixel EMA 0.5; target class 'polyps'. Metrics/stats as polypgen_confirm.py.
Demo videos: the 3 longest segments overall.  Usage: python realcolon_confirm.py --gvit segdelt5=<ckpt> [...] --out X
"""
import argparse, glob, json, os, re, subprocess, tarfile, time, xml.etree.ElementTree as ET
import importlib.util, numpy as np, cv2, torch
ap = argparse.ArgumentParser(); ap.add_argument("--gvit", nargs="+", required=True); ap.add_argument("--out", default="realcolon_confirm")
ap.add_argument("--demos", type=int, default=3); args = ap.parse_args()
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py"); v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda"); RC = "ext_data/real-colon"; os.makedirs(args.out, exist_ok=True); A = 0.5
n01 = lambda a: (np.maximum(a - a.min(), 0) / (np.ptp(a) + 1e-12)).astype(np.float32)


def load(path, additive):
    pl = v5.load_checkpoint_payload(path); cls = list(pl["classes"])
    m = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=len(cls), is_gvit=2 if additive else False, pretrained=True, additive=additive)
    sd = m.state_dict(); m.load_state_dict({k: v for k, v in pl["state_dict"].items() if k in sd and sd[k].shape == v.shape}, strict=False)
    return m.to(dev).eval(), cls.index("polyps")


GV = {n: load(p, True) for n, p in (s.split("=", 1) for s in args.gvit)}
V, VP = load("artifacts_vit_base/lora_weights_2dt_vit_base_clean.pth", False)


def gvit_rel(model, tp, frames):
    with torch.no_grad(), v5._amp_ctx(dev):
        model(v5.mv_tensor(frames, dev))
    return np.maximum(model.kernel_contributions(tp).detach().float().cpu().numpy()[-1], 0), model.core.patch_embed.cached_weights.float().cpu().numpy()[-1]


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


def metrics(maps, tis, masks):
    m14 = [cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA) for m in maps]
    corr = [np.corrcoef(m14[k - 1].ravel(), m14[k].ravel())[0, 1] for k in range(1, len(maps)) if m14[k].std() > 0 and m14[k - 1].std() > 0]
    pk = [np.unravel_index(int(np.argmax(m * t)), m.shape) for m, t in zip(maps, tis)]
    jump = [np.hypot(pk[k][0] - pk[k - 1][0], pk[k][1] - pk[k - 1][1]) for k in range(1, len(pk))]
    fl = [np.abs(maps[k] - maps[k - 1])[tis[k] & tis[k - 1]].mean() for k in range(1, len(maps))]
    pos = [k for k in range(len(maps)) if masks[k].any()]
    f = lambda x: float(np.mean(x)) if len(x) else float("nan")
    return dict(corr=f(corr), jump_px=f(jump), flicker=f(fl), pointing=f([float(masks[k][pk[k]]) for k in pos]),
                in_mask=f([float((maps[k] * masks[k]).sum() / (maps[k].sum() + 1e-8)) for k in pos]))


def boxes(vid):
    out = {}
    for x in glob.glob(f"{RC}/{vid}_annotations/*.xml"):
        r = ET.parse(x).getroot(); obs = r.findall("object")
        if obs:
            W, H = float(r.find("size/width").text), float(r.find("size/height").text)
            out[int(re.findall(r"_(\d+)\.xml", x)[0])] = (W, H, [[float(o.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax")] for o in obs])
    return out


segs = []
for vid in json.load(open(f"{RC}/CHOSEN.json"))["chosen_videos"]:
    bx = boxes(vid); fr = sorted(bx); runs, cur = [], [fr[0]] if fr else []
    for a, b in zip(fr, fr[1:]):
        if b - a <= 3:
            cur.append(b)
        else:
            runs.append(cur); cur = [b]
    runs.append(cur)
    for r in [r for r in runs if len(r) >= 30]:   # AMENDMENT (before final run): all qualifying runs, not the first 3

        start = max(0, r[0] - 66); segs.append((vid, list(range(start, min(r[0] + 150, r[-1]) + 1)), bx))
print("segments:", len(segs), flush=True)
need = {}
for vid, rng_, _ in segs:
    need.setdefault(vid, set()).update(rng_)
for vid, idx in need.items():                                     # extract only the needed frames
    d = f"{RC}/{vid}_frames_sel"; os.makedirs(d, exist_ok=True)
    if len(os.listdir(d)) >= len(idx):
        continue
    with tarfile.open(f"{RC}/{vid}_frames.tar.gz") as tf:
        for m in tf:
            k = re.findall(r"_(\d+)\.jpg$", m.name)
            if k and int(k[0]) in idx and not os.path.exists(os.path.join(d, os.path.basename(m.name))):
                m.name = os.path.basename(m.name); tf.extract(m, d)
    print("extracted", vid, flush=True)

CONDS = [f"{n}_ks" for n in GV] + [f"{n}_raw" for n in GV] + ["vit_gc", "vit_gc_ema"]
rows, demo_ids = [], set(sorted(range(len(segs)), key=lambda i: -len(segs[i][1]))[:args.demos])
for si, (vid, idx, bx) in enumerate(segs):
    imgs, masks = [], []
    for k in idx:
        p = f"{RC}/{vid}_frames_sel/{vid}_{k}.jpg"
        im = cv2.imread(p)
        if im is None:
            continue
        imgs.append(v5.clean_frame(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)))
        m = np.zeros((224, 224), bool)
        if k in bx:
            W, H, bb = bx[k]
            for x0, y0, x1, y1 in bb:
                m[int(y0 / H * 224):int(np.ceil(y1 / H * 224)), int(x0 / W * 224):int(np.ceil(x1 / W * 224))] = True
        masks.append(m)
    res = {c: [] for c in CONDS}; lat = {c: [] for c in CONDS}; tis, msk, raw = [], [], []; state = {}
    for t in range(66, len(imgs), 3):
        win = imgs[t - 66:t + 1:6]; tis.append(v5.get_valid_region(imgs[t])); msk.append(masks[t]); raw.append(imgs[t])
        for n, (gm, tp) in GV.items():
            t0 = time.time(); rel, w = gvit_rel(gm, tp, win); torch.cuda.synchronize(); ms = (time.time() - t0) * 1000
            res[f"{n}_raw"].append(splat(rel, w)); state[n] = rel if n not in state else A * rel + (1 - A) * state[n]
            res[f"{n}_ks"].append(splat(state[n], w)); lat[f"{n}_raw"].append(ms); lat[f"{n}_ks"].append(ms)
        t0 = time.time(); gc = gradcam(win); torch.cuda.synchronize(); ms = (time.time() - t0) * 1000
        res["vit_gc"].append(gc); state["gc"] = gc if "gc" not in state else A * gc + (1 - A) * state["gc"]
        res["vit_gc_ema"].append(n01(state["gc"])); lat["vit_gc"].append(ms); lat["vit_gc_ema"].append(ms)
    if len(tis) < 5:
        continue
    name = f"{vid}_s{si}"
    for c in CONDS:
        rows.append(dict(seg=name, cond=c, steps=len(tis), latency_ms=float(np.mean(lat[c])), **metrics(res[c], tis, msk)))
    print(name, len(tis), " ".join(f"{r['cond']}:fl={r['flicker']:.3f},pt={r['pointing']:.2f}" for r in rows[-len(CONDS):]), flush=True)
    if si in demo_ids:
        g = next(iter(GV)); path = f"{args.out}/demo_{name}.mp4"
        vw = cv2.VideoWriter(path + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 8, (1344, 488))
        for k in range(len(tis)):
            def over(m):
                return (0.55 * raw[k] + 0.45 * cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
            panels = [raw[k].copy(), over(res["vit_gc_ema"][k]), over(res[f"{g}_ks"][k])]
            cnt, _ = cv2.findContours(msk[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for p in panels:
                cv2.drawContours(p, cnt, -1, (0, 255, 0), 1)
            bar = np.full((40, 1344, 3), 245, np.uint8)
            for x, txt in ((10, "Input + expert polyp box (green)"), (458, "ViT + Grad-CAM (smoothed)"), (906, "GViT built-in (kernel-smoothed)")):
                cv2.putText(bar, txt, (x, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
            vw.write(cv2.cvtColor(np.vstack([bar, cv2.resize(np.hstack(panels), (1344, 448))]), cv2.COLOR_RGB2BGR))
        vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]); os.remove(path + ".raw.mp4")

json.dump(rows, open(f"{args.out}/per_segment.json", "w"), indent=1)
segn = sorted({r["seg"] for r in rows}); val = {(r["seg"], r["cond"]): r for r in rows}; rng = np.random.default_rng(0)
summ = {c: {m: float(np.nanmean([val[(s, c)][m] for s in segn])) for m in ("corr", "jump_px", "flicker", "pointing", "in_mask", "latency_ms")} for c in CONDS}
tests = []
for n in GV:
    for ref, other in ((f"{n}_ks", "vit_gc_ema"), (f"{n}_raw", "vit_gc")):
        for m in ("corr", "jump_px", "flicker", "pointing", "in_mask"):
            d = np.array([val[(s, ref)][m] - val[(s, other)][m] for s in segn]); d = d[~np.isnan(d)]
            p = float((np.abs((rng.choice([-1, 1], (20000, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
            tests.append([f"{ref} vs {other}", m, float(d.mean()), p])
order = np.argsort([t[3] for t in tests]); prev = 0
for r, i in enumerate(order):
    prev = max(prev, min(1, tests[i][3] * (len(tests) - r))); tests[i].append(prev)
json.dump({"n_segments": len(segn), "summary": summ, "tests": tests}, open(f"{args.out}/stats.json", "w"), indent=1)
print("n segments", len(segn))
for c, d in summ.items():
    print(f"{c:<18}", "  ".join(f"{k}={v:.3f}" for k, v in d.items()))
for t in tests:
    print(f"{t[0]:<28} {t[1]:<9} diff={t[2]:+.3f} p_holm={t[4]:.3g}")
print("REALCOLON DONE")
