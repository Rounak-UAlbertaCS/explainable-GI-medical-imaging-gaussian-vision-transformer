"""Real-time explanation stability: GViT built-in kernel attribution vs post-hoc Grad-CAM.

PRE-SPECIFIED (written before any result was seen, 2026-12-10)
  Question  : in live video, is GViT's built-in explanation steadier than post-hoc Grad-CAM on a standard ViT,
              while staying faithful and real-time?
  Data      : the 34 held-out HyperKvasir test videos (video split; never used for training or model selection),
              first 30 s of each, overlays masked, one explanation every 3rd frame (~8 per second).
  Primary   : frame-to-frame map correlation on tissue, GViT-window-builtin vs ViT-window-GradCAM.
  Secondary : peak jump (px), flicker (mean |map_t - map_t-1| on tissue), faithfulness gain (drop in p(pred)
              when the top 15 % of tissue is blurred, minus the drop for the same mask shifted to a random
              tissue location), latency (ms per explained step), lag added by EMA smoothing (ms).
  Conditions (each explains the predicted class for the newest frame of the stream):
    gvit_w_builtin   GViT, 12-frame window model, built-in Gaussian-kernel attribution         (proposed)
    vit_w_gradcam    ViT-Base, 12-frame window model, Grad-CAM (last block)                      (main baseline)
    vit_w_gradcam_ema  same, maps smoothed with EMA alpha 0.5                                  (smoothing baseline)
    gvit_w_gradcam   GViT window model explained with Grad-CAM                     (model vs explainer ablation)
    gvit_s_builtin   GViT single-frame (2D) model, built-in attribution         (window vs Gaussians ablation)
    vit_s_gradcam    ViT-Base single-frame (2D) model, Grad-CAM
    gvit_w_builtin_treg  GViT window model trained with the temporal regulariser ('cleant'), built-in
  Statistics: unit = video; paired sign-flip permutation test (20,000), Holm over the comparisons of
              gvit_w_builtin with every other condition, bootstrap 95 % CI (5,000). All results reported.
  AMENDMENT 1 (2026-12-10, after a 1-video, 4-s smoke test, before the main run): Grad-CAM maps come from a
              14x14 grid upsampled smoothly, GViT maps are much finer, and frame-to-frame correlation rewards
              smooth maps. The stability metrics are therefore ALSO computed on all maps downsampled to the same
              14x14 grid (corr14, jump14_px, flicker14). Both versions are reported; neither is dropped.
  AMENDMENT 2 (2026-12-10, before any main-run result): two retrained GViT video models are added as
              EXPLORATORY conditions (--extra), not part of the primary test: 'cleant5' (temporal regulariser
              0.5) and 'segt5' (explanation-guided 2D fine-tune on Kvasir-SEG, then temporal regulariser 0.5).
              They are compared with vit_w_gradcam and vit_w_gradcam_ema in a separate, labelled Holm family.
  AMENDMENT 3 (2026-12-10, after the main run): EXPLORATORY conditions for two GViT improvements, each compared at
              the SAME smoothing strength as the Grad-CAM baseline (EMA weight 0.5, nothing tuned on test data):
              'additive' = additive kernel head (class score = exact sum of per-kernel contributions, read without
              gradients); '_ks' = kernel-space smoothing (EMA of each Gaussian kernel's contribution, re-splatted
              through the CURRENT kernels, so it moves with the tissue); 'gradcam_ema' re-run with the fixed lag
              metric. lag_ms = shift L (0-5 steps) that maximises the 14x14 correlation between the smoothed map at
              t and the method's own unsmoothed map at t-L.
Usage: python rt_jitter_eval.py --shard 0 --nshards 2 --out rt_jitter   (then: python rt_jitter_eval.py --stats)
"""
import argparse, csv, glob, importlib.util, json, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--seconds", type=float, default=30.0)
ap.add_argument("--every", type=int, default=3)
ap.add_argument("--faith-every", type=int, default=10)
ap.add_argument("--max-videos", type=int, default=0)
ap.add_argument("--out", default="rt_jitter")
ap.add_argument("--stats", action="store_true")
ap.add_argument("--extra", nargs="*", default=[], help="name=key|checkpoint[|method]; method: builtin (default), "
                "builtin_ks, additive, additive_ks, gradcam_ema")
ap.add_argument("--ks-alpha", type=float, default=0.5)
ap.add_argument("--split", default="test")
ap.add_argument("--skip-base", action="store_true", help="run only the --extra conditions")
ap.add_argument("--extra-dirs", nargs="*", default=[], help="(stats) further result folders to include")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
CONDS = ["gvit_w_builtin", "vit_w_gradcam", "vit_w_gradcam_ema", "gvit_w_gradcam", "gvit_s_builtin",
         "vit_s_gradcam", "gvit_w_builtin_treg"]
METRICS = ["corr", "jump_px", "flicker", "corr14", "jump14_px", "flicker14", "faith_gain_pp", "latency_ms", "lag_ms"]


# ------------------------------------------------------------------ statistics
def stats():
    rows = []
    for d in [args.out] + args.extra_dirs:
        for f in glob.glob(os.path.join(d, "per_video_*.csv")):
            rows += list(csv.DictReader(open(f)))
    extra = sorted({r["cond"] for r in rows} - set(CONDS))
    vids = sorted({r["video"] for r in rows})
    val = {(r["video"], r["cond"], m): float(r[m]) for r in rows for m in METRICS if r.get(m) not in ("", "nan", None)}
    rng = np.random.default_rng(0)
    out = {"n_videos": len(vids), "summary": {}, "tests": {}}
    for c in CONDS + extra:
        out["summary"][c] = {m: float(np.nanmean([val.get((v, c, m), np.nan) for v in vids])) for m in METRICS}
    families = [("primary", "gvit_w_builtin", CONDS[1:])]
    families += [(f"exploratory:{e}", e, ["vit_w_gradcam", "vit_w_gradcam_ema"]) for e in extra]
    for fam, ref, others in families:
      for m in ["corr", "jump_px", "flicker", "corr14", "jump14_px", "flicker14", "faith_gain_pp"]:
        res = []
        for c in others:
            d = np.array([val.get((v, ref, m), np.nan) - val.get((v, c, m), np.nan) for v in vids])
            d = d[~np.isnan(d)]
            if len(d) < 3:
                continue
            obs = d.mean()
            flips = rng.choice([-1, 1], size=(20000, len(d)))
            p = float((np.abs((flips * d).mean(1)) >= abs(obs) - 1e-12).mean())
            boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
            res.append([c, float(obs), p, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(d)])
        order = np.argsort([r[2] for r in res]); k = len(res); prev = 0.0
        for rank, i in enumerate(order):                         # Holm step-down
            prev = max(prev, min(1.0, res[i][2] * (k - rank))); res[i].append(prev)
        out["tests"][f"{fam} | {m}"] = [dict(zip(["vs", "diff_gvit_minus", "p", "ci_lo", "ci_hi", "n", "p_holm"], r)) for r in res]
    json.dump(out, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))
    for m, t in out["tests"].items():
        print(f"\n{m}: (reference) minus ...")
        for r in t:
            print(f"  {r['vs']:<22} {r['diff_gvit_minus']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  p_holm={r['p_holm']:.4g}  n={r['n']}")


if args.stats:
    stats(); sys.exit(0)

# ------------------------------------------------------------------ models
import cv2, torch
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py")
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda")
REG = {m["key"]: m for m in v5.MODEL_REGISTRY.values()}


def load(key, path, additive=False):
    meta = REG[key]
    pl = v5.load_checkpoint_payload(path)
    classes = list(pl["classes"])
    m = v5.UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(classes), is_gvit=meta["is_gvit"], pretrained=True,
                              additive=additive)
    sd, msd = {}, m.state_dict()
    for k, v in pl["state_dict"].items():
        tk = k if k.startswith(("core.", "view_pooling.")) else f"core.{k}"
        if tk in msd and msd[tk].shape == v.shape:
            sd[tk] = v
    m.load_state_dict(sd, strict=False)
    print(f"loaded {path}: {len(sd)} tensors", flush=True)
    return m.to(dev).eval(), classes


M = {}
if not args.skip_base:
    M = {"gvit_w": load("gvit2_base", "artifacts_gvit2_base/lora_weights_2dt_gvit2_base_clean.pth"),
         "gvit_w_treg": load("gvit2_base", "artifacts_gvit2_base/lora_weights_2dt_gvit2_base_cleant.pth"),
         "vit_w": load("vit_base", "artifacts_vit_base/lora_weights_2dt_vit_base_clean.pth"),
         "gvit_s": load("gvit2_base", "artifacts_gvit2_base/lora_weights_gvit2_base_clean.pth"),
         "vit_s": load("vit_base", "artifacts_vit_base/lora_weights_vit_base_clean.pth")}
EXTRA, METHOD = [], {}
for _spec in args.extra:
    _name, _rest = _spec.split("=", 1)
    _parts = _rest.split("|")
    _key, _path = _parts[0], _parts[1]
    METHOD[_name] = _parts[2] if len(_parts) > 2 else "builtin"
    M[_name] = load(_key, _path, additive=METHOD[_name].startswith("additive")); EXTRA.append(_name)
RUN_CONDS = ([] if args.skip_base else CONDS) + EXTRA


def norm01(a):
    a = np.maximum(a - a.min(), 0.0)
    return (a / (a.max() + 1e-12)).astype(np.float32)


LAST = {}   # kernel relevances / weights of the newest frame from the last builtin or additive call


def splat(rel, w):
    """Kernel relevances (N,) through kernel weights (N, 784) -> 224x224 map in [0, 1] (same rendering as built-in)."""
    m = (np.maximum(rel, 0.0)[None] @ w)[0].reshape(28, 28).astype(np.float32)
    return norm01(cv2.GaussianBlur(cv2.resize(m, (224, 224), interpolation=cv2.INTER_CUBIC), (0, 0), 3.0))


def explain(model, frames, method):
    """Returns (map for the newest frame 224x224 in [0,1], per-frame maps (V,224,224), predicted idx, probs)."""
    x = v5.mv_tensor(frames, dev) if len(frames) > 1 else v5.rgb_to_tensor(frames[0]).unsqueeze(0).to(dev)
    if method.startswith("additive"):
        with torch.no_grad(), v5._amp_ctx(dev):
            logits = model(x)
        probs = torch.softmax(logits.float(), 1)[0].cpu().numpy(); pi = int(probs.argmax())
        rel = model.kernel_contributions(pi).detach().cpu().numpy()                # (V, N), exact, no gradients
        w = model.core.patch_embed.cached_weights.float().cpu().numpy()            # (V, N, 784)
        maps = np.stack([splat(rel[k], w[k]) for k in range(len(rel))])
        LAST.update(rel=rel[-1], w=w[-1])
        return maps[-1], maps, pi, probs
    if method.startswith("builtin"):
        if len(frames) > 1:
            sal, rel, logits = v5.token_attribution_mv(model, frames, None, dev, x=x, return_extra=True)
        else:
            sal, rel, logits = v5.token_attribution_mv(model, frames, None, dev, x=x.unsqueeze(1), return_extra=True)
        w = model.core.patch_embed.cached_weights
        if w is not None and rel.ndim == 2:
            LAST.update(rel=rel[-1], w=w[-1].float().cpu().numpy())
        probs = torch.softmax(logits.float(), 1)[0].cpu().numpy()
        return norm01(sal[-1]), np.stack([norm01(s) for s in sal]), int(probs.argmax()), probs
    # Grad-CAM for transformers: tokens entering the last block (blocks[-1].norm1), as in pytorch-grad-cam.
    # (The last block's output patch tokens get no gradient: the head reads only the CLS token.)
    store = {}
    blk = model.core.blocks[-1].norm1
    h = blk.register_forward_hook(lambda mod, i, o: store.__setitem__("t", o))
    try:
        xi = x.detach().clone()
        with torch.enable_grad(), v5._amp_ctx(dev):
            logits = model(xi)
            pi = int(logits.detach().float().argmax(1)[0])
            (g,) = torch.autograd.grad(logits[:, pi].float().sum(), store["t"])
    finally:
        h.remove()
    npre = getattr(model.core, "num_prefix_tokens", 1)
    t, g = store["t"].detach().float()[:, npre:], g.float()[:, npre:]          # (V, N, C)
    cam = torch.relu((t * g.mean(1, keepdim=True)).sum(-1))                     # (V, N)
    w = getattr(model.core.patch_embed, "cached_weights", None)
    if getattr(model, "is_gvit", False) and w is not None:                       # GViT tokens -> image via kernels
        cam = torch.bmm(cam.unsqueeze(1), w.float()).squeeze(1)
    side = int(round(cam.shape[-1] ** 0.5))
    maps = cam.view(-1, side, side).cpu().numpy()
    maps = np.stack([norm01(cv2.resize(mm, (224, 224), interpolation=cv2.INTER_LINEAR)) for mm in maps])
    probs = torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()
    return maps[-1], maps, pi, probs


def faith_gain(model, frames, maps, pred, rng):
    """Drop in p(pred) when the top 15 % of tissue (per frame, from its own map) is blurred, minus the drop
    for the same masks shifted to a random location. Percentage points."""
    def prob(fr):
        with torch.no_grad(), v5._amp_ctx(dev):
            x = v5.mv_tensor(fr, dev) if len(fr) > 1 else v5.rgb_to_tensor(fr[0]).unsqueeze(0).to(dev)
            return float(torch.softmax(model(x).float(), 1)[0, pred])
    p0 = prob(frames)
    dy, dx = rng.integers(-60, 61, size=2)
    sal_f, ctl_f = [], []
    for fr, mp in zip(frames, maps):
        tis = v5.get_valid_region(fr)
        cut = np.quantile(mp[tis], 0.85) if tis.any() else 1.0
        mk = tis & (mp >= cut)
        ck = np.roll(np.roll(mk, dy, 0), dx, 1) & tis
        bl = cv2.GaussianBlur(fr, (0, 0), 8)
        sal_f.append(np.where(mk[..., None], bl, fr)); ctl_f.append(np.where(ck[..., None], bl, fr))
    return 100.0 * ((p0 - prob(sal_f)) - (p0 - prob(ctl_f)))


def series_metrics(maps, tissues):
    corr, jump = v5.temporal_stability(np.stack(maps), np.stack(tissues))
    fl = [float(np.abs(maps[k] - maps[k - 1])[tissues[k] & tissues[k - 1]].mean())
          for k in range(1, len(maps)) if (tissues[k] & tissues[k - 1]).sum() > 100]
    return corr, jump, (float(np.mean(fl)) if fl else float("nan"))


def series_metrics14(maps, tissues):
    """Same metrics after every map is reduced to a common 14x14 grid (area average), tissue = majority."""
    m14 = [cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA) for m in maps]
    t14 = [cv2.resize(t.astype(np.float32), (14, 14), interpolation=cv2.INTER_AREA) > 0.5 for t in tissues]
    corrs, jumps, fl = [], [], []
    for k in range(1, len(m14)):
        both = t14[k] & t14[k - 1]
        if both.sum() >= 20:
            a, b = m14[k - 1][both], m14[k][both]
            if a.std() > 1e-8 and b.std() > 1e-8:
                corrs.append(float(np.corrcoef(a, b)[0, 1]))
            fl.append(float(np.abs(norm01(m14[k]) - norm01(m14[k - 1]))[both].mean()))
        p0 = np.unravel_index(int(np.argmax(m14[k - 1] * t14[k - 1])), (14, 14))
        p1 = np.unravel_index(int(np.argmax(m14[k] * t14[k])), (14, 14))
        jumps.append(16.0 * float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))
    f = lambda v: float(np.mean(v)) if v else float("nan")
    return f(corrs), f(jumps), f(fl)


def peak_track(maps, tissues):
    return np.array([np.unravel_index(int(np.argmax(m * t)), m.shape) for m, t in zip(maps, tissues)], float)


# ------------------------------------------------------------------ run
rows = [r for r in csv.DictReader(open("hyperkvasir-clips/video_split_manifest.csv", newline="")) if r["split"].strip() == args.split]
rows = [r for r in rows if os.path.exists(os.path.join("hyper-kvasir-sample", r["class"], r["video"] + ".avi"))]
rows = rows[args.shard::args.nshards]
if args.max_videos:
    rows = rows[:args.max_videos]
out_csv = os.path.join(args.out, f"per_video_{args.shard}.csv")
done = {r["video"] for r in csv.DictReader(open(out_csv))} if os.path.exists(out_csv) else set()
fh = open(out_csv, "a", newline="")
wr = csv.DictWriter(fh, fieldnames=["video", "class", "cond", "steps", "pred_majority", "correct"] + METRICS)
if not done:
    wr.writeheader()
stride, need = 6, 11 * 6 + 1
rng = np.random.default_rng(0)
_dummy = [np.zeros((224, 224, 3), np.uint8) + 100] * 12            # warm-up so latencies are not inflated
base_method = lambda m: "gradcam" if m.startswith("gradcam") else m.replace("_ks", "")
for _k, _m in M.items():
    for _meth in ([base_method(METHOD[_k])] if _k in METHOD else ["builtin", "gradcam"]):
        explain(_m[0], _dummy if "_w" in _k else _dummy[:1], _meth)

def lag_steps(sm, raw):
    """Shift L (0-5) maximising the mean 14x14 correlation between smoothed map t and own raw map t-L."""
    s14 = [cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA).ravel() for m in sm]
    r14 = [cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA).ravel() for m in raw]
    def score(L):
        cs = [np.corrcoef(s14[t], r14[t - L])[0, 1] for t in range(L, len(s14)) if s14[t].std() > 0 and r14[t - L].std() > 0]
        return np.mean(cs) if cs else -1
    return max(range(0, 6), key=score)
for r in rows:
    if r["video"] in done:
        continue
    cap = cv2.VideoCapture(os.path.join("hyper-kvasir-sample", r["class"], r["video"] + ".avi"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    buf, fidx = [], 0
    acc = {c: {"maps": [], "tis": [], "lat": [], "pred": [], "faith": [], "raw": []} for c in RUN_CONDS}
    ema, state = None, {}
    while fidx < int(args.seconds * fps) + need:
        ok, fr = cap.read()
        if not ok:
            break
        buf.append(v5.clean_frame(cv2.cvtColor(cv2.resize(fr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)))
        buf = buf[-need:]; fidx += 1
        if len(buf) < need or (fidx - need) % args.every:
            continue
        window, newest = buf[::stride], buf[-1]
        tis = v5.get_valid_region(newest)
        step = len(acc[RUN_CONDS[0]]["maps"])
        jobs = [] if args.skip_base else [
                ("gvit_w_builtin", M["gvit_w"][0], window, "builtin"), ("vit_w_gradcam", M["vit_w"][0], window, "gradcam"),
                ("gvit_w_gradcam", M["gvit_w"][0], window, "gradcam"), ("gvit_s_builtin", M["gvit_s"][0], [newest], "builtin"),
                ("vit_s_gradcam", M["vit_s"][0], [newest], "gradcam"), ("gvit_w_builtin_treg", M["gvit_w_treg"][0], window, "builtin")]
        jobs += [(e, M[e][0], window, base_method(METHOD[e])) for e in EXTRA]
        for c, model, frames, meth in jobs:
            torch.cuda.synchronize(); t0 = time.time()
            mp, maps, pi, _ = explain(model, frames, meth)
            sm = METHOD.get(c, "")
            if sm.endswith("_ks"):                       # kernel-space EMA, re-splatted through the current kernels
                acc[c]["raw"].append(mp)
                st = state.get(c)
                st = LAST["rel"] if st is None else args.ks_alpha * LAST["rel"] + (1 - args.ks_alpha) * st
                state[c] = st
                mp = splat(st, LAST["w"])
            elif sm == "gradcam_ema":                     # pixel-space EMA, same weight
                acc[c]["raw"].append(mp)
                st = state.get(c)
                st = mp if st is None else args.ks_alpha * mp + (1 - args.ks_alpha) * st
                state[c] = st
                mp = norm01(st)
            torch.cuda.synchronize(); lat = (time.time() - t0) * 1000.0
            a = acc[c]; a["maps"].append(mp); a["tis"].append(tis); a["lat"].append(lat); a["pred"].append(pi)
            if step % args.faith_every == 0:
                a["faith"].append(faith_gain(model, frames, maps, pi, rng))
            if c == "vit_w_gradcam":
                ema = mp if ema is None else 0.5 * mp + 0.5 * ema
                e = acc["vit_w_gradcam_ema"]; e["maps"].append(norm01(ema)); e["tis"].append(tis); e["lat"].append(lat); e["pred"].append(pi)
    cap.release()
    n = len(acc[RUN_CONDS[0]]["maps"])
    if n < 5:
        print("skip (too short)", r["video"], flush=True); continue
    best_lag, step_ms = 0, 1000.0 * args.every / fps
    if not args.skip_base:
        raw_peaks = peak_track(acc["vit_w_gradcam"]["maps"], acc["vit_w_gradcam"]["tis"])
        ema_peaks = peak_track(acc["vit_w_gradcam_ema"]["maps"], acc["vit_w_gradcam_ema"]["tis"])
        best_lag = min(range(0, 6), key=lambda L: np.mean(np.hypot(*(ema_peaks[L:] - raw_peaks[:len(raw_peaks) - L]).T)))
    for c in RUN_CONDS:
        a = acc[c]
        cond_lag = lag_steps(a["maps"], a["raw"]) if a["raw"] else (best_lag if c == "vit_w_gradcam_ema" else 0)
        corr, jump, fl = series_metrics(a["maps"], a["tis"])
        c14, j14, f14 = series_metrics14(a["maps"], a["tis"])
        cls = M[c][1] if c in EXTRA else (M["gvit_w"][1] if "_w" in c else M["gvit_s"][1])
        maj = max(set(a["pred"]), key=a["pred"].count)
        wr.writerow({"video": r["video"], "class": r["class"], "cond": c, "steps": n, "pred_majority": cls[maj],
                     "correct": int(cls[maj] == r["class"]), "corr": corr, "jump_px": jump, "flicker": fl,
                     "corr14": c14, "jump14_px": j14, "flicker14": f14,
                     "faith_gain_pp": float(np.mean(a["faith"])) if a["faith"] else float("nan"),
                     "latency_ms": float(np.mean(a["lat"])), "lag_ms": cond_lag * step_ms})
    fh.flush()
    print(f"{r['class']:<22} {r['video'][:8]} steps {n}  " + "  ".join(
        f"{c} {series_metrics(acc[c]['maps'], acc[c]['tis'])[0]:.3f}" for c in RUN_CONDS[:2] + EXTRA[-1:]), flush=True)
fh.close()
print("SHARD DONE", args.shard)
