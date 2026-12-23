"""Liver-metastasis CT (TCIA CRLM): fine-tune + slice-scroll explanation test. EXPLORATORY, design fixed 2026-12-11.
Task: does this liver slice contain a metastasis? Patient split from crlm_prep.py (70/15/15, seed 0).
Recipe from the group project's Studies 23-26: fine 28x28 kernel grid (resolution is what helps), wider Gaussian size range
(size learning was the big effect), lesion-mask + deletion losses (those Gaussians did not move to lesions), small
lesions oversampled 2x (GViT won only on small multifocal metastases), liver-windowed CT, slices not surfaces.
  GViT : additive head, CE + mask-share + deletion loss.     ViT-Base: CE only, explained by Grad-CAM (standard use).
Selection on validation patients only. Test: scroll through every liver slice of each test patient in order;
compare GViT (raw, kernel EMA 0.5) with Grad-CAM (raw, pixel EMA 0.5): steadiness, peak jump, flicker on the liver,
pointing / in-mask on tumour slices, latency; paired sign-flip permutation per patient, Holm. Demo videos for the
3 test patients with the most tumour slices.   Usage: python crlm_gvit.py train|test
"""
import glob, importlib.util, json, os, random, subprocess, sys, time
import numpy as np, cv2, torch, torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py"); v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda"); torch.manual_seed(0); random.seed(0); np.random.seed(0)
D = "ext_data/crlm_slices"; S = json.load(open(f"{D}/split.json")); OUT = "crlm_out"; os.makedirs(OUT, exist_ok=True)
CK = {"gvit": f"{OUT}/gvit_crlm.pth", "vit": f"{OUT}/vit_crlm.pth"}


def patient(pid):
    ks = sorted(int(os.path.basename(f)[4:7]) for f in glob.glob(f"{D}/{pid}/img_*.png"))
    rd = lambda n, k: cv2.imread(f"{D}/{pid}/{n}_{k:03d}.png", cv2.IMREAD_GRAYSCALE)
    return [(np.repeat(rd("img", k)[..., None], 3, 2), rd("tum", k) > 127, rd("liv", k) > 127) for k in ks]


def build(kind):
    m = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=2, is_gvit=2 if kind == "gvit" else False, pretrained=True, additive=kind == "gvit")
    pe = m.core.patch_embed
    if kind == "gvit" and hasattr(pe, "sigma_range"):
        pe.sigma_range = 3.0                     # wider size range (Study 26: size learning matters most)
    return m.to(dev)


X = lambda ims: torch.stack([v5.rgb_to_tensor(i) for i in ims]).to(dev)
blur = lambda x: gaussian_blur(x, kernel_size=49, sigma=8.0)


def contrib(model, x, t=1):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok = model.core.forward_features(x)
    h = tok[:, getattr(model.core, "num_prefix_tokens", 1):].float(); a = torch.softmax(model.kernel_attn(h).squeeze(-1).float(), -1)
    head = model.core.get_classifier(); lg = head((a.unsqueeze(-1) * h).sum(1)); c = a * (h @ head.weight[t].float())
    return lg, F.relu(c), model.core.patch_embed.cached_weights.float()


def logits(model, kind, x):
    if kind == "gvit":
        return contrib(model, x)[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x).float()


def train(kind):
    tr = [s for p in S["train"] for s in patient(p)]; va = [s for p in S["val"] for s in patient(p)]
    pos = [s for s in tr if s[1].any()]; neg = [s for s in tr if not s[1].any()]
    w = np.array([2.0 if s[1].sum() < 400 else 1.0 for s in pos]); w /= w.sum()        # small lesions x2
    print(kind, "train slices", len(tr), "tumour", len(pos), "val", len(va), flush=True)
    model = build(kind); prm = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(prm, lr=1e-4, weight_decay=0.01)
    best, rng = None, np.random.default_rng(0)
    for ep in range(1, 9):
        model.train(); t0 = time.time()
        for _ in range(250):
            b = [pos[i] for i in rng.choice(len(pos), 8, p=w)] + [neg[i] for i in rng.choice(len(neg), 8)]
            fl = rng.random(16) < 0.5; ims = [s[0][:, ::-1].copy() if f else s[0] for s, f in zip(b, fl)]
            mk = torch.tensor(np.stack([s[1][:, ::-1].copy() if f else s[1] for s, f in zip(b, fl)]), device=dev)
            y = torch.tensor([1] * 8 + [0] * 8, device=dev); x = X(ims)
            if kind == "gvit":
                lg, c, W = contrib(model, x); maps = torch.bmm(c.unsqueeze(1), W).squeeze(1)
                m28 = F.adaptive_avg_pool2d(mk.float().unsqueeze(1), 28).flatten(1)
                l_mask = (1 - (maps[:8] * m28[:8]).sum(1) / (maps[:8].sum(1) + 1e-8)).mean()
                up = F.interpolate(maps[:8].detach().view(-1, 1, 28, 28), size=224, mode="bilinear")[:, 0]
                top = up >= torch.quantile(up.flatten(1), 0.85, dim=1)[:, None, None]
                l_del = torch.softmax(contrib(model, torch.where(top[:, None], blur(x[:8]), x[:8]))[0].float(), 1)[:, 1].mean()
                loss = F.cross_entropy(lg.float(), y, label_smoothing=0.1) + l_mask + l_del
            else:
                loss = F.cross_entropy(logits(model, kind, x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(prm, 1.0); opt.step()
        model.eval(); pr = []
        with torch.no_grad():
            for i in range(0, len(va), 64):
                pr += logits(model, kind, X([s[0] for s in va[i:i + 64]])).argmax(1).cpu().tolist()
        yv = np.array([s[1].any() for s in va]); pr = np.array(pr)
        bacc = 50 * ((pr[yv] == 1).mean() + (pr[~yv] == 0).mean())
        print(f"{kind} epoch {ep}: val balanced acc {bacc:.2f}% | {time.time() - t0:.0f}s", flush=True)
        if best is None or bacc > best:
            best = bacc; torch.save({k: v for k, v in model.state_dict().items()}, CK[kind])
    print(kind, "SELECTED val balanced acc", best, flush=True)


def gradcam(model, x):
    st = {}; h = model.core.blocks[-1].norm1.register_forward_hook(lambda m, i, o: st.__setitem__("t", o))
    try:
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x); (g,) = torch.autograd.grad(lg[:, 1].float().sum(), st["t"])
    finally:
        h.remove()
    t, g = st["t"].detach().float()[0, 1:], g.float()[0, 1:]
    return cv2.resize(torch.relu((t * g.mean(0, keepdim=True)).sum(-1)).view(14, 14).cpu().numpy(), (224, 224))


n01 = lambda a: (np.maximum(a - a.min(), 0) / (np.ptp(a) + 1e-12)).astype(np.float32)
splat = lambda c, W: n01(cv2.GaussianBlur(cv2.resize((c[None] @ W)[0].reshape(28, 28).astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC), (0, 0), 3.0))


def test():
    G = build("gvit"); G.load_state_dict(torch.load(CK["gvit"]), strict=False); G.eval()
    V = build("vit"); V.load_state_dict(torch.load(CK["vit"]), strict=False); V.eval()
    CONDS = ["gvit_raw", "gvit_ks", "vit_gc", "vit_gc_ema"]; rows = []
    demo = sorted(S["test"], key=lambda p: -S["stats"][p]["tumour_slices"])[:3]
    for pid in S["test"]:
        sl = patient(pid); res = {c: [] for c in CONDS}; lat = {c: [] for c in CONDS}; st = {}
        for im, tm, lv in sl:
            x = X([im]); t0 = time.time()
            with torch.no_grad():
                _, c, W = contrib(G, x)
            c, W = c[0].cpu().numpy(), W[0].cpu().numpy(); torch.cuda.synchronize(); mg = (time.time() - t0) * 1000
            st["g"] = c if "g" not in st else 0.5 * c + 0.5 * st["g"]
            res["gvit_raw"].append(splat(c, W)); res["gvit_ks"].append(splat(st["g"], W))
            t0 = time.time(); gc = n01(gradcam(V, x)); torch.cuda.synchronize(); mv = (time.time() - t0) * 1000
            st["v"] = gc if "v" not in st else 0.5 * gc + 0.5 * st["v"]
            res["vit_gc"].append(gc); res["vit_gc_ema"].append(n01(st["v"]))
            for k_, ms in (("gvit_raw", mg), ("gvit_ks", mg), ("vit_gc", mv), ("vit_gc_ema", mv)):
                lat[k_].append(ms)
        tis = [s[2] for s in sl]; msk = [s[1] for s in sl]
        for c in CONDS:
            maps = res[c]; m14 = [cv2.resize(m, (14, 14), interpolation=cv2.INTER_AREA) for m in maps]
            corr = [np.corrcoef(m14[k - 1].ravel(), m14[k].ravel())[0, 1] for k in range(1, len(maps)) if m14[k].std() > 0 and m14[k - 1].std() > 0]
            pk = [np.unravel_index(int(np.argmax(m * t)), m.shape) for m, t in zip(maps, tis)]
            jump = [np.hypot(pk[k][0] - pk[k - 1][0], pk[k][1] - pk[k - 1][1]) for k in range(1, len(pk))]
            fl = [np.abs(maps[k] - maps[k - 1])[tis[k] | tis[k - 1]].mean() for k in range(1, len(maps))]
            pos = [k for k in range(len(maps)) if msk[k].any()]
            f = lambda v: float(np.mean(v)) if len(v) else float("nan")
            rows.append(dict(pid=pid, cond=c, corr=f(corr), jump_px=f(jump), flicker=f(fl), pointing=f([float(msk[k][pk[k]]) for k in pos]),
                             in_mask=f([float((maps[k] * msk[k]).sum() / (maps[k].sum() + 1e-8)) for k in pos]), latency_ms=f(lat[c])))
        print(pid, len(sl), " ".join(f"{r['cond']}:fl={r['flicker']:.3f},pt={r['pointing']:.2f}" for r in rows[-4:]), flush=True)
        if pid in demo:
            frames = []
            over = lambda g, m: (0.55 * g + 0.45 * cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
            for k, (im, tm, lv) in enumerate(sl):
                ps = [im.copy(), over(im, res["vit_gc_ema"][k]), over(im, res["gvit_ks"][k])]
                cnt, _ = cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for p_ in ps:
                    cv2.drawContours(p_, cnt, -1, (0, 255, 0), 1)
                bar = np.full((40, 1344, 3), 245, np.uint8)
                for xx, txt in ((10, "CT slice + metastasis (green)"), (458, "ViT + Grad-CAM (smoothed)"), (906, "GViT built-in (kernel-smoothed)")):
                    cv2.putText(bar, txt, (xx, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
                frames.append(np.vstack([bar, cv2.resize(np.hstack(ps), (1344, 448))]))
            path = f"{OUT}/demo_crlm_{pid}.mp4"; vw = cv2.VideoWriter(path + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 6, (1344, 488))
            for fr in frames:
                vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]); os.remove(path + ".raw.mp4")
    json.dump(rows, open(f"{OUT}/per_patient.json", "w"), indent=1)
    pids = sorted({r["pid"] for r in rows}); val = {(r["pid"], r["cond"]): r for r in rows}; rng = np.random.default_rng(0)
    MET = ["corr", "jump_px", "flicker", "pointing", "in_mask", "latency_ms"]
    summ = {c: {m: float(np.nanmean([val[(p, c)][m] for p in pids])) for m in MET} for c in CONDS}; tests = []
    for a, b in (("gvit_ks", "vit_gc_ema"), ("gvit_raw", "vit_gc")):
        for m in MET[:5]:
            d = np.array([val[(p, a)][m] - val[(p, b)][m] for p in pids]); d = d[~np.isnan(d)]
            tests.append([f"{a} vs {b}", m, float(d.mean()), float((np.abs((rng.choice([-1, 1], (20000, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())])
    order = np.argsort([t[3] for t in tests]); prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1, tests[i][3] * (len(tests) - r))); tests[i].append(prev)
    json.dump({"n_patients": len(pids), "summary": summ, "tests": tests}, open(f"{OUT}/stats.json", "w"), indent=1)
    print("n patients", len(pids))
    for c, d in summ.items():
        print(f"{c:<12}", "  ".join(f"{k}={v:.3f}" for k, v in d.items()))
    for t in tests:
        print(f"{t[0]:<22} {t[1]:<9} diff={t[2]:+.3f} p_holm={t[4]:.3g}")
    print("CRLM TEST DONE")


if sys.argv[1] == "train":
    train("gvit"); train("vit")
else:
    test()
