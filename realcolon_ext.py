"""Extended REAL-Colon test (fixed before running, 2026-12-11). Same 144 segments and rules as realcolon_confirm.py.
Methods (all target 'polyps', newest frame of the 12-frame window, raw and EMA 0.5):
  GViT segdelt5 additive (kernel contributions; EMA in kernel space)
  ViT-Base: Grad-CAM, Grad-CAM++ (last-block input tokens), attention rollout (class-agnostic)
Added outcomes:
  lag_steps  = shift L (0-8 explanation steps) minimising the mean distance between the map peak at t+L and the polyp-box
               centre at t (how far the explanation trails the real lesion motion); also peak-to-box distance at L=0.
  faith_pp   = drop in p(polyps) when the top-15 % tissue of the map is blurred in all 12 frames, minus the drop for the
               same mask shifted to a random position (every 5th step).
Usage: python realcolon_ext.py --shard 0 --nshards 2 ; then python realcolon_ext.py --stats
"""
import argparse, glob, json, os, re, time, xml.etree.ElementTree as ET
import importlib.util, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--stats", action="store_true"); ap.add_argument("--demo", type=int, default=0, help="only make demo videos for the N longest segments")
ap.add_argument("--demo2", action="store_true"); ap.add_argument("--label", nargs="*", default=[])
ap.add_argument("--curve", action="store_true", help="exploratory deletion-curve faithfulness only")
ap.add_argument("--pick", type=int, nargs="*", default=[], help="with --demo: global segment indices to film")
ap.add_argument("--out", default="realcolon_ext"); args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
METHODS = ["gvit", "gradcam", "gradcampp", "rollout"]
CONDS = [f"{m}_{s}" for m in METHODS for s in ("raw", "ema")]
MET = ["corr", "jump_px", "flicker", "pointing", "lag_steps", "dist_px", "faith_pp", "latency_ms"]

if args.stats:
    rows = sum((json.load(open(f)) for f in glob.glob(f"{args.out}/rows_*.json")), [])
    segs = sorted({r["seg"] for r in rows}); val = {(r["seg"], r["cond"]): r for r in rows}; rng = np.random.default_rng(0)
    summ = {c: {m: float(np.nanmean([val[(s, c)][m] for s in segs if (s, c) in val])) for m in MET} for c in CONDS}
    tests = []
    for s_ in ("raw", "ema"):
        for b in ("gradcam", "gradcampp", "rollout"):
            for m in ("corr", "jump_px", "flicker", "lag_steps", "dist_px", "faith_pp"):
                d = np.array([val[(s, f"gvit_{s_}")][m] - val[(s, f"{b}_{s_}")][m] for s in segs if (s, f"gvit_{s_}") in val])
                d = d[~np.isnan(d)]
                p = float((np.abs((rng.choice([-1, 1], (20000, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
                tests.append([f"gvit_{s_} vs {b}_{s_}", m, float(d.mean()), p])
    order = np.argsort([t[3] for t in tests]); prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1, tests[i][3] * (len(tests) - r))); tests[i].append(prev)
    json.dump({"n_segments": len(segs), "summary": summ, "tests": tests}, open(f"{args.out}/stats.json", "w"), indent=1)
    print("n segments", len(segs))
    for c, d in summ.items():
        print(f"{c:<14}", "  ".join(f"{k}={v:.3f}" for k, v in d.items()))
    for t in tests:
        print(f"{t[0]:<26} {t[1]:<10} diff={t[2]:+.3f} p_holm={t[4]:.3g}")
    raise SystemExit

import cv2, torch
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py"); v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda"); RC = "ext_data/real-colon"; A = 0.5
n01 = lambda a: (np.maximum(a - a.min(), 0) / (np.ptp(a) + 1e-12)).astype(np.float32)


def load(path, additive):
    pl = v5.load_checkpoint_payload(path); cls = list(pl["classes"])
    m = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=len(cls), is_gvit=2 if additive else False, pretrained=True, additive=additive)
    sd = m.state_dict(); m.load_state_dict({k: v for k, v in pl["state_dict"].items() if k in sd and sd[k].shape == v.shape}, strict=False)
    return m.to(dev).eval(), cls.index("polyps")


G, GP = load("artifacts_gvit2_base/lora_weights_2dt_gvit2_base_segdelt5.pth", True)
V, VP = load("artifacts_vit_base/lora_weights_2dt_vit_base_clean.pth", False)
for blk in V.core.blocks:
    blk.attn.fused_attn = False
ATT, REC = [], [False]
for blk in V.core.blocks:
    blk.attn.attn_drop.register_forward_hook(lambda m, i, o: ATT.append(o.detach()) if REC[0] else None)
up = lambda m14: n01(cv2.resize(m14.astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR))


def gvit(win):
    with torch.no_grad(), v5._amp_ctx(dev):
        G(v5.mv_tensor(win, dev))
    rel = np.maximum(G.kernel_contributions(GP).detach().float().cpu().numpy()[-1], 0)
    return rel, G.core.patch_embed.cached_weights.float().cpu().numpy()[-1]


def splat(rel, w):
    m = (rel[None] @ w)[0].reshape(28, 28).astype(np.float32)
    return n01(cv2.GaussianBlur(cv2.resize(m, (224, 224), interpolation=cv2.INTER_CUBIC), (0, 0), 3.0))


def vit_maps(win):
    """One forward + backward on ViT: Grad-CAM, Grad-CAM++ and attention rollout for the newest frame."""
    ATT.clear(); REC[0] = True; st = {}
    h = V.core.blocks[-1].norm1.register_forward_hook(lambda m, i, o: st.__setitem__("t", o))
    try:
        with torch.enable_grad(), v5._amp_ctx(dev):
            lg = V(v5.mv_tensor(win, dev)); (g,) = torch.autograd.grad(lg[:, VP].float().sum(), st["t"])
    finally:
        h.remove(); REC[0] = False
    a, g = st["t"].detach().float()[-1, 1:], g.float()[-1, 1:]                     # (196, C)
    gc = torch.relu((a * g.mean(0, keepdim=True)).sum(-1))
    g2, g3 = g ** 2, g ** 3
    alpha = g2 / (2 * g2 + a.sum(0, keepdim=True) * g3 + 1e-8)
    gcpp = torch.relu((a * (alpha * torch.relu(g)).sum(0, keepdim=True)).sum(-1))
    R = torch.eye(197, device=dev)
    for at in ATT[:12]:
        x = at[-1].float().mean(0) + torch.eye(197, device=dev); x = x / x.sum(-1, keepdim=True); R = x @ R
    ro = R[0, 1:]
    return [up(t.view(14, 14).cpu().numpy()) for t in (gc, gcpp, ro)]


def faith(model_kind, win, mp, rng, frac=0.15):
    m = mp >= np.quantile(mp, 1 - frac); dy, dx = rng.integers(-60, 61, size=2); c = np.roll(np.roll(m, dy, 0), dx, 1)
    def prob(mask):
        fr = [np.where(mask[..., None], cv2.GaussianBlur(f, (0, 0), 8), f) for f in win] if mask is not None else win
        mod, tp = (G, GP) if model_kind == "gvit" else (V, VP)
        with torch.no_grad(), v5._amp_ctx(dev):
            return float(torch.softmax(mod(v5.mv_tensor(fr, dev)).float(), 1)[0, tp])
    p0 = prob(None)
    return 100 * ((p0 - prob(m)) - (p0 - prob(c)))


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
    for a_, b_ in zip(fr, fr[1:]):
        if b_ - a_ <= 3:
            cur.append(b_)
        else:
            runs.append(cur); cur = [b_]
    runs.append(cur)
    for r in [r for r in runs if len(r) >= 30]:
        segs.append((vid, list(range(max(0, r[0] - 66), min(r[0] + (450 if args.demo2 else 150), r[-1]) + 1)), bx))
if args.pick:      # global segment index = shard + nshards * local index
    segs = [segs[i] for i in args.pick]
else:
    segs = sorted(segs, key=lambda s: -len(s[1]))[:args.demo] if args.demo else segs[args.shard::args.nshards]
rows = []


def blur_prob(kind, win, mp):
    """Demo helper: newest frame with the top-15 % region blurred, and p(polyps) before / after."""
    m = mp >= np.quantile(mp, 0.85); mod, tp = (G, GP) if kind == "gvit" else (V, VP)
    fr = [np.where(m[..., None], cv2.GaussianBlur(f, (0, 0), 8), f) for f in win]
    with torch.no_grad(), v5._amp_ctx(dev):
        p0, p1 = (float(torch.softmax(mod(v5.mv_tensor(x, dev)).float(), 1)[0, tp]) for x in (win, fr))
    return fr[-1].copy(), p0, p1


def put(img, txt, y=20, col=(255, 255, 255)):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(img, (2, y - h - 5), (10 + w, y + 5), (20, 20, 20), -1)
    cv2.putText(img, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


def write_mp4(path, frames, fps=8):
    import subprocess
    h, w = frames[0].shape[:2]; vw = cv2.VideoWriter(path + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]); os.remove(path + ".raw.mp4")


def make_demos(name, raw, msk, cen, res, wins, tis):
    over = lambda f, m: (0.55 * f + 0.45 * cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
    def box(p, k):
        cnt, _ = cv2.findContours(msk[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(p, cnt, -1, (0, 255, 0), 1)
    def title(txt, w):
        b = np.full((34, w, 3), 245, np.uint8); cv2.putText(b, txt, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA); return b
    # 1. baselines: all smoothed at the same strength, running flicker shown on each panel
    names = [("gradcam_ema", "Grad-CAM"), ("gradcampp_ema", "Grad-CAM++"), ("rollout_ema", "Attn rollout"), ("gvit_ema", "GViT built-in")]
    fl = {c: [] for c, _ in names}; out = []
    for k in range(len(raw)):
        ps = [raw[k].copy()]; put(ps[0], "Input + polyp box"); box(ps[0], k)
        for c, lab in names:
            if k:
                fl[c].append(np.abs(res[c][k] - res[c][k - 1])[tis[k] & tis[k - 1]].mean())
            p = over(raw[k], res[c][k]); box(p, k); put(p, lab); put(p, f"flicker {np.mean(fl[c]) if fl[c] else 0:.3f}", 214); ps.append(p)
        out.append(np.vstack([title("Same video, all smoothed equally: which explanation stays steady?", 1120), np.hstack(ps)]))
    write_mp4(f"{args.out}/demo_baselines_{name}.mp4", out)
    # 2. lag: peak of each explanation vs the true polyp centre, with 6-step trails
    out = []; tr = {"gvit_ema": [], "gradcam_ema": []}; col = {"gvit_ema": (255, 140, 0), "gradcam_ema": (0, 200, 255)}
    for k in range(len(raw)):
        f = raw[k].copy(); box(f, k)
        for c in tr:
            pk = np.unravel_index(int(np.argmax(res[c][k] * tis[k])), res[c][k].shape); tr[c] = (tr[c] + [(int(pk[1]), int(pk[0]))])[-6:]
            for a_, b_ in zip(tr[c], tr[c][1:]):
                cv2.line(f, a_, b_, col[c], 1, cv2.LINE_AA)
            cv2.circle(f, tr[c][-1], 5, col[c], -1)
        if cen[k] is not None:
            cv2.drawMarker(f, (int(cen[k][1]), int(cen[k][0])), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        f = cv2.resize(f, (448, 448)); put(f, "green +: polyp centre", 22, (0, 255, 0)); put(f, "orange: GViT peak", 44, (255, 140, 0)); put(f, "cyan: Grad-CAM peak", 66, (0, 200, 255))
        out.append(np.vstack([title("Does the explanation follow the polyp?", 448), f]))
    write_mp4(f"{args.out}/demo_lag_{name}.mp4", out)
    # 3. faithfulness: blur what each method highlights and show how p(polyp) changes
    out = []
    for k in range(len(raw)):
        ps = []
        for c, kind, lab in (("gradcam_ema", "vit", "Grad-CAM"), ("gvit_ema", "gvit", "GViT")):
            b, p0, p1 = blur_prob(kind, wins[k], res[c][k]); a = over(raw[k], res[c][k]); put(a, f"{lab}: highlighted"); box(a, k)
            put(b, f"{lab}: highlight blurred"); put(b, f"p(polyp) {p0:.2f} -> {p1:.2f}", 214, (255, 255, 0)); ps += [a, b]
        out.append(np.vstack([title("Faithfulness: hide the highlighted tissue - does the model's answer change?", 896), np.hstack(ps)]))
    write_mp4(f"{args.out}/demo_faith_{name}.mp4", out)
    print("demos written", name, flush=True)


def make_demo2(name, raw, msk, res, tis, label):
    """Raw Grad-CAM | smoothed Grad-CAM | GViT, peak trails, and a live flicker graph underneath."""
    np.savez_compressed(f"{args.out}/maps_{label.split()[0]}_{name}.npz", raw=np.stack(raw), msk=np.stack(msk), tis=np.stack(tis),
                        gcr=np.stack(res["gradcam_raw"]), gc=np.stack(res["gradcam_ema"]), gv=np.stack(res["gvit_ema"]))
    C = [("gradcam_raw", "Grad-CAM (raw, post-hoc)", (220, 60, 60)), ("gradcam_ema", "Grad-CAM (smoothed)", (0, 170, 255)), ("gvit_ema", "GViT built-in", (255, 140, 0))]
    over = lambda f, m: (0.55 * f + 0.45 * cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
    fl = {c: [0.0] for c, _, _ in C}
    for c, _, _ in C:
        for k in range(1, len(raw)):
            fl[c].append(float(np.abs(res[c][k] - res[c][k - 1])[tis[k] & tis[k - 1]].mean()))
    top = max(max(v) for v in fl.values()) + 1e-6; tr = {c: [] for c, _, _ in C}; out = []
    for k in range(len(raw)):
        cnt, _ = cv2.findContours(msk[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        p0 = raw[k].copy(); cv2.drawContours(p0, cnt, -1, (0, 255, 0), 1); put(p0, "Input + polyp box"); ps = [p0]
        for c, lab, col in C:
            p = over(raw[k], res[c][k]); cv2.drawContours(p, cnt, -1, (0, 255, 0), 1)
            put(p, lab, 20, col); put(p, f"avg flicker {np.mean(fl[c][1:k + 1]) if k else 0:.3f}", 214, col); ps.append(p)
        g = np.full((150, 896, 3), 255, np.uint8)
        for c, lab, col in C:
            sm = np.convolve(fl[c], np.ones(5) / 5, mode="same")              # 5-step running mean for readability
            pts = [(int(10 + j * 876 / max(1, len(raw) - 1)), int(140 - 125 * sm[j] / top)) for j in range(k + 1)]
            for a_, b_ in zip(pts, pts[1:]):
                cv2.line(g, a_, b_, col, 2, cv2.LINE_AA)
        cv2.putText(g, "frame-to-frame change (lower = steadier)", (10, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
        hdr = np.full((34, 896, 3), 245, np.uint8)
        cv2.putText(hdr, f"REAL-Colon test video ({label})  |  graph: how much each map changes per frame", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        out.append(np.vstack([hdr, np.hstack(ps), g]))
    write_mp4(f"{args.out}/demo_supremacy_{label.split()[0]}_{name}.mp4", out, fps=6)
    print("demo2 written", name, flush=True)


rng = np.random.default_rng(args.shard)
for si, (vid, idx, bx) in enumerate(segs):
    imgs, masks, cents = [], [], []
    for k in idx:
        im = cv2.imread(f"{RC}/{vid}_frames_sel/{vid}_{k}.jpg")
        if im is None:
            continue
        imgs.append(v5.clean_frame(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)))
        m = np.zeros((224, 224), bool); c = None
        if k in bx:
            W, H, bb = bx[k]; x0, y0, x1, y1 = bb[0]
            for b in bb:
                m[int(b[1] / H * 224):int(np.ceil(b[3] / H * 224)), int(b[0] / W * 224):int(np.ceil(b[2] / W * 224))] = True
            c = ((y0 + y1) / 2 / H * 224, (x0 + x1) / 2 / W * 224)
        masks.append(m); cents.append(c)
    res = {c: [] for c in CONDS}; lat = {c: [] for c in CONDS}; fai = {c: [] for c in CONDS}; tis, msk, cen = [], [], []; stt = {}; raws, wins = [], []
    for step, t in enumerate(range(66, len(imgs), 1 if args.demo2 else 3)):
        win = imgs[t - 66:t + 1:6]; tis.append(v5.get_valid_region(imgs[t])); msk.append(masks[t]); cen.append(cents[t])
        if args.demo:
            raws.append(imgs[t]); wins.append(win)
        t0 = time.time(); rel, w = gvit(win); torch.cuda.synchronize(); lg_ = (time.time() - t0) * 1000
        stt["gvit"] = rel if "gvit" not in stt else A * rel + (1 - A) * stt["gvit"]
        new = {"gvit_raw": splat(rel, w), "gvit_ema": splat(stt["gvit"], w)}
        t0 = time.time(); vm = vit_maps(win); torch.cuda.synchronize(); lv = (time.time() - t0) * 1000
        for name, mp in zip(("gradcam", "gradcampp", "rollout"), vm):
            stt[name] = mp if name not in stt else A * mp + (1 - A) * stt[name]
            new[f"{name}_raw"], new[f"{name}_ema"] = mp, n01(stt[name])
        for c in CONDS:
            res[c].append(new[c]); lat[c].append(lg_ if c.startswith("gvit") else lv)
            if args.curve:     # EXPLORATORY deletion curve: mean gain over 5-50 % blurred, smoothed maps only
                if step % 5 == 0 and c.endswith("_ema"):
                    fai[c].append(np.mean([faith("gvit" if c.startswith("gvit") else "vit", win, new[c], rng, q) for q in (0.05, 0.1, 0.2, 0.3, 0.5)]))
            elif step % 5 == 0 and not args.demo:
                fai[c].append(faith("gvit" if c.startswith("gvit") else "vit", win, new[c], rng))
    if len(tis) < 8:
        continue
    if args.demo and args.demo2:
        make_demo2(f"{vid}_{si}", raws, msk, res, tis, args.label[segs.index((vid, idx, bx))] if args.label else ""); continue
    if args.demo:
        make_demos(f"{vid}_{si}", raws, msk, cen, res, wins, tis); continue
    if args.curve:
        rows += [dict(seg=f"{vid}_{args.shard}_{si}", cond=c, auc_pp=float(np.mean(fai[c]))) for c in CONDS if c.endswith("_ema")]
        json.dump(rows, open(f"{args.out}/curve_{args.shard}.json", "w")); print(si, vid, flush=True); continue
    for c in CONDS:
        maps = res[c]
        m14 = [cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA) for m in maps]
        corr = [np.corrcoef(m14[k - 1].ravel(), m14[k].ravel())[0, 1] for k in range(1, len(maps)) if m14[k].std() > 0 and m14[k - 1].std() > 0]
        pk = [np.unravel_index(int(np.argmax(m * tt)), m.shape) for m, tt in zip(maps, tis)]
        jump = [np.hypot(pk[k][0] - pk[k - 1][0], pk[k][1] - pk[k - 1][1]) for k in range(1, len(pk))]
        fl = [np.abs(maps[k] - maps[k - 1])[tis[k] & tis[k - 1]].mean() for k in range(1, len(maps))]
        pos = [k for k in range(len(maps)) if msk[k].any()]
        def dist(L):
            d = [np.hypot(pk[k + L][0] - cen[k][0], pk[k + L][1] - cen[k][1]) for k in range(len(pk) - L) if cen[k] is not None]
            return np.mean(d) if d else np.inf
        lag = int(min(range(0, 9), key=dist))
        f = lambda x: float(np.mean(x)) if len(x) else float("nan")
        rows.append(dict(seg=f"{vid}_{args.shard}_{si}", cond=c, steps=len(tis), corr=f(corr), jump_px=f(jump), flicker=f(fl),
                         pointing=f([float(msk[k][pk[k]]) for k in pos]), lag_steps=float(lag), dist_px=float(dist(0)),
                         faith_pp=f(fai[c]), latency_ms=f(lat[c])))
    print(si, vid, len(tis), " ".join(f"{r['cond']}:lag={r['lag_steps']:.0f},fl={r['flicker']:.3f}" for r in rows[-len(CONDS):][::2]), flush=True)
    json.dump(rows, open(f"{args.out}/rows_{args.shard}.json", "w"))
print("SHARD DONE", args.shard)
