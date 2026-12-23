"""EXPLORATORY (fixed 2026-12-11). Same models as the REAL-Colon test (GViT segdelt5 additive; ViT-Base clean).
Test 1 speed: ms per explained frame (12-frame window, newest frame explained), GPU and CPU, for GViT built-in,
  Grad-CAM, Grad-CAM++ (same cost as Grad-CAM) and Score-CAM (64 highest-activation channels, batched; a generous
  cut of the usual all-channel version). fps = 1000 / ms.
Test 2 robustness: REAL-Colon frames cut into chunks of 200 consecutive frames (unit), 3 windows per chunk. Each window
  is perturbed (noise sd 0.03, brightness +15 %, blur sd 1.5, JPEG q 30); per method: correlation (14x14) between clean
  and perturbed map, peak shift (px), prediction unchanged. GViT vs Grad-CAM, paired permutation per chunk, Holm.
"""
import glob, io, json, os, time, importlib.util
import numpy as np, cv2, torch
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py"); v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
OUT = "rt_bench"; os.makedirs(OUT, exist_ok=True)
n01 = lambda a: (np.maximum(a - a.min(), 0) / (np.ptp(a) + 1e-12)).astype(np.float32)


def load(path, additive, dev):
    pl = v5.load_checkpoint_payload(path); cls = list(pl["classes"])
    m = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=len(cls), is_gvit=2 if additive else False, pretrained=True, additive=additive)
    sd = m.state_dict(); m.load_state_dict({k: v for k, v in pl["state_dict"].items() if k in sd and sd[k].shape == v.shape}, strict=False)
    return m.to(dev).eval(), cls.index("polyps")


def methods(dev):
    G, GP = load("artifacts_gvit2_base/lora_weights_2dt_gvit2_base_segdelt5.pth", True, dev)
    V, VP = load("artifacts_vit_base/lora_weights_2dt_vit_base_clean.pth", False, dev)
    amp = (lambda: v5._amp_ctx(dev)) if dev.type == "cuda" else (lambda: torch.autocast("cpu", enabled=False))

    def gvit(win):
        with torch.no_grad(), amp():
            lg = G(v5.mv_tensor(win, dev))
        rel = np.maximum(G.kernel_contributions(GP).detach().float().cpu().numpy()[-1], 0)
        w = G.core.patch_embed.cached_weights.float().cpu().numpy()[-1]
        m = (rel[None] @ w)[0].reshape(28, 28).astype(np.float32)
        return n01(cv2.resize(m, (224, 224), interpolation=cv2.INTER_CUBIC)), int(lg.argmax())

    def grad(win, pp=False):
        st = {}; h = V.core.blocks[-1].norm1.register_forward_hook(lambda m, i, o: st.__setitem__("t", o))
        try:
            with torch.enable_grad(), amp():
                lg = V(v5.mv_tensor(win, dev)); (g,) = torch.autograd.grad(lg[:, VP].float().sum(), st["t"])
        finally:
            h.remove()
        a, g = st["t"].detach().float()[-1, 1:], g.float()[-1, 1:]
        if pp:
            g2, g3 = g ** 2, g ** 3; al = g2 / (2 * g2 + a.sum(0, keepdim=True) * g3 + 1e-8); w = (al * torch.relu(g)).sum(0, keepdim=True)
        else:
            w = g.mean(0, keepdim=True)
        return n01(cv2.resize(torch.relu((a * w).sum(-1)).view(14, 14).cpu().numpy(), (224, 224))), int(lg.argmax())

    def scorecam(win, K=64):
        st = {}; h = V.core.blocks[-1].norm1.register_forward_hook(lambda m, i, o: st.__setitem__("t", o))
        x = v5.mv_tensor(win, dev)
        with torch.no_grad(), amp():
            lg = V(x)
        h.remove()
        a = st["t"].float()[-1, 1:]                                   # (196, C)
        top = a.mean(0).topk(K).indices; maps = a[:, top].T.view(K, 1, 14, 14)
        maps = torch.nn.functional.interpolate(maps, size=224, mode="bilinear"); mn = maps.flatten(1).min(1)[0].view(K, 1, 1, 1)
        maps = (maps - mn) / (maps.flatten(1).max(1)[0].view(K, 1, 1, 1) - mn + 1e-8)
        sc = []
        with torch.no_grad(), amp():
            for i in range(0, K, 16):
                xb = x.repeat(min(16, K - i), *[1] * (x.dim() - 1)) if x.dim() == 5 else x
                mk = maps[i:i + 16]
                if x.dim() == 5:                                       # (B, V, C, H, W): mask the newest frame only
                    xb = xb.clone(); xb[:, -1] = xb[:, -1] * mk
                sc.append(torch.softmax(V(xb).float(), 1)[:, VP])
        s = torch.cat(sc)
        return n01((s.view(K, 1, 1) * maps[:, 0]).sum(0).relu().cpu().numpy()), int(lg.argmax())
    return {"gvit": gvit, "gradcam": grad, "gradcampp": lambda w: grad(w, True), "scorecam": scorecam}


frames = []
for d in sorted(glob.glob("ext_data/real-colon/*_frames_sel")):
    fs = sorted(glob.glob(f"{d}/*.jpg"), key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    frames += [fs[i:i + 200] for i in range(0, len(fs) - 199, 200)]
rd = lambda p: v5.clean_frame(cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA))
win_of = lambda ch, t: [rd(p) for p in ch[t - 66:t + 1:6]]

# ---- Test 1: speed
speed = {}
for devname in ("cuda", "cpu"):
    dev = torch.device(devname); M = methods(dev); w = win_of(frames[0], 100); n = 30 if devname == "cuda" else 4
    for name, f in M.items():
        f(w)                                                          # warm-up
        if devname == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            f(w)
        if devname == "cuda": torch.cuda.synchronize()
        ms = (time.time() - t0) * 1000 / n; speed[f"{devname}_{name}"] = ms
        print(f"{devname:<5} {name:<10} {ms:8.1f} ms  {1000 / ms:6.1f} fps", flush=True)
    del M; torch.cuda.empty_cache()
json.dump(speed, open(f"{OUT}/speed.json", "w"), indent=1)

# ---- Test 2: robustness (GPU)
dev = torch.device("cuda"); M = methods(dev); rng = np.random.default_rng(0)


def jpeg(im, q=30):
    ok, b = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.cvtColor(cv2.imdecode(b, 1), cv2.COLOR_BGR2RGB)


PERT = {"noise": lambda im: np.clip(im + rng.normal(0, 0.03 * 255, im.shape), 0, 255).astype(np.uint8),
        "bright": lambda im: np.clip(im.astype(np.float32) * 1.15, 0, 255).astype(np.uint8),
        "blur": lambda im: cv2.GaussianBlur(im, (0, 0), 1.5), "jpeg": jpeg}
rows = []
for ci, ch in enumerate(frames):
    acc = {}
    for t in (80, 130, 190):
        w = win_of(ch, t); tis = v5.get_valid_region(w[-1])
        for mname in ("gvit", "gradcam"):
            m0, p0 = M[mname](w); m14 = cv2.resize(m0, (14, 14), interpolation=cv2.INTER_AREA); pk0 = np.unravel_index(int(np.argmax(m0 * tis)), m0.shape)
            for pn, pf in PERT.items():
                m1, p1 = M[mname]([pf(im) for im in w]); n14 = cv2.resize(m1, (14, 14), interpolation=cv2.INTER_AREA)
                pk1 = np.unravel_index(int(np.argmax(m1 * tis)), m1.shape)
                c = np.corrcoef(m14.ravel(), n14.ravel())[0, 1] if m14.std() > 0 and n14.std() > 0 else np.nan
                for k, v in (("corr", c), ("shift_px", np.hypot(pk0[0] - pk1[0], pk0[1] - pk1[1])), ("same_pred", float(p0 == p1))):
                    acc.setdefault((mname, pn, k), []).append(v)
    for (mname, pn, k), v in acc.items():
        rows.append(dict(chunk=ci, method=mname, pert=pn, metric=k, value=float(np.nanmean(v))))
    if ci % 10 == 0:
        print("chunk", ci, "/", len(frames), flush=True)
json.dump(rows, open(f"{OUT}/robust_rows.json", "w"))
val = {(r["chunk"], r["method"], r["pert"], r["metric"]): r["value"] for r in rows}; chunks = sorted({r["chunk"] for r in rows}); tests = []
for pn in list(PERT) + ["all"]:
    for k in ("corr", "shift_px", "same_pred"):
        ps = list(PERT) if pn == "all" else [pn]
        g = np.array([np.nanmean([val[(c, "gvit", p, k)] for p in ps]) for c in chunks]); v = np.array([np.nanmean([val[(c, "gradcam", p, k)] for p in ps]) for c in chunks])
        d = g - v; d = d[~np.isnan(d)]
        p = float((np.abs((rng.choice([-1, 1], (20000, len(d))) * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
        tests.append([pn, k, float(np.nanmean(g)), float(np.nanmean(v)), p])
order = np.argsort([t[4] for t in tests]); prev = 0
for r, i in enumerate(order):
    prev = max(prev, min(1, tests[i][4] * (len(tests) - r))); tests[i].append(prev)
json.dump({"n_chunks": len(chunks), "speed": speed, "tests": tests}, open(f"{OUT}/stats.json", "w"), indent=1)
print("n chunks", len(chunks))
for t in tests:
    print(f"{t[0]:<7} {t[1]:<10} gvit={t[2]:.3f} gradcam={t[3]:.3f} p_holm={t[5]:.3g}")
print("RT BENCH DONE")
