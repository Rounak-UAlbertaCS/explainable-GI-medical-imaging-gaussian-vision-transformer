"""Faithfulness-guided fine-tuning of the additive-head GViT (exploratory, amendment 4).

Start: the 2D additive-head GViT ('add'). Per step, with a Kvasir v2 batch (8 classes) and a Kvasir-SEG batch:
  CE(Kvasir v2)                                        keep classification accuracy
  CE(Kvasir-SEG, 'polyps')                             polyps are polyps
  lam_mask * (1 - share of positive contributions inside the expert mask)          explanation on the lesion
  lam_del  * p_polyp(image with its top-15 % attributed tissue blurred)           deletion: what is shown matters
  lam_suf  * CE(image with everything outside the mask blurred, 'polyps')          sufficiency: the lesion suffices
The explanation is the additive head's exact per-kernel contribution (forward pass, differentiable), splatted
through the learned Gaussian kernels, so no second-order gradients are needed.
Selection (held-out 200 Kvasir-SEG images, never trained on): highest deletion gain (the same blur-top-15 %
vs shifted-mask test as the video evaluation) among epochs whose Kvasir v2 val accuracy is within 1.0 point of
the start. Output: artifacts_gvit2_base/lora_weights_gvit2_base_<tag>.pth (additive head).
"""
import argparse, glob, importlib.util, json, os, random, time
import numpy as np, cv2, torch, torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="artifacts_gvit2_base/lora_weights_gvit2_base_add.pth")
ap.add_argument("--tag", default="segdel")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lam-mask", type=float, default=1.0)
ap.add_argument("--lam-del", type=float, default=1.0)
ap.add_argument("--lam-suf", type=float, default=0.5)
ap.add_argument("--extra-seg", nargs="*", default=[], help="extra image globs with masks in a sibling 'masks' folder")
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py")
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda"); torch.manual_seed(0); random.seed(0); np.random.seed(0)
pl = v5.load_checkpoint_payload(args.start)
classes = list(pl["classes"]); POLYP = classes.index("polyps")
model = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=len(classes), is_gvit=2, pretrained=True, additive=True)
msd = model.state_dict()
n_ok = model.load_state_dict({k: v for k, v in pl["state_dict"].items() if k in msd and msd[k].shape == v.shape}, strict=False)
model = model.to(dev)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
NPRE = getattr(model.core, "num_prefix_tokens", 1)


def contrib_forward(x, target):
    """Differentiable additive forward on single images: logits (B,C) and kernel contribution maps (B,784)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok = model.core.forward_features(x)
    h = tok[:, NPRE:].float()
    a = torch.softmax(model.kernel_attn(h).squeeze(-1).float(), -1)
    head = model.core.get_classifier()
    logits = head((a.unsqueeze(-1) * h).sum(1))
    c = a * (h @ head.weight[target].float())                                         # (B, N) exact contributions
    maps = torch.bmm(F.relu(c).unsqueeze(1), model.core.patch_embed.cached_weights.float()).squeeze(1)
    return logits, maps


def load(p, flip=False, mask=False):
    if mask:
        m = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_NEAREST) > 127
        return m[:, ::-1].copy() if flip else m
    im = v5.clean_frame(cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA))
    return im[:, ::-1].copy() if flip else im


X = lambda ims: torch.stack([v5.rgb_to_tensor(i) for i in ims]).to(dev)
blur = lambda x: gaussian_blur(x, kernel_size=49, sigma=8.0)
seg = sorted(glob.glob("ext_data/kvasir-seg/Kvasir-SEG/images/*.jpg")); rng = random.Random(0); rng.shuffle(seg)
seg_tr, seg_te = seg[:800], seg[800:]                                                 # same split as seg_guided_ft.py
def mk_of(p):
    q = p.replace("/images/", "/masks/")
    if os.path.exists(q):
        return q
    c = glob.glob(os.path.splitext(q)[0] + ".*")
    return c[0] if c else q
for g_ in args.extra_seg:                                                             # extra centres: training only
    seg_tr += [p for p in sorted(glob.glob(g_)) if os.path.exists(mk_of(p))]
print("training images with masks:", len(seg_tr), flush=True)
kv_tr = [(p, classes.index(c)) for c in classes for p in glob.glob(f"kvasir-split/train/{c}/*.jpg")]
kv_va = [(p, classes.index(c)) for c in classes for p in glob.glob(f"kvasir-split/val/{c}/*.jpg")]


def top15(maps28, tis):
    """Top-15 % of tissue by the (detached) map, as a 224x224 mask."""
    m = F.interpolate(maps28.detach().view(-1, 1, 28, 28), size=224, mode="bilinear", align_corners=False)[:, 0]
    out = torch.zeros_like(m, dtype=torch.bool)
    for i in range(len(m)):
        t = tis[i]
        if t.any():
            out[i] = t & (m[i] >= torch.quantile(m[i][t], 0.85))
    return out


@torch.no_grad()
def val_acc():
    model.eval(); ok = 0
    for i in range(0, len(kv_va), 64):
        ch = kv_va[i:i + 64]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr = model(X([load(p) for p, _ in ch])).argmax(1).cpu().numpy()
        ok += int((pr == np.array([y for _, y in ch])).sum())
    return 100.0 * ok / len(kv_va)


@torch.no_grad()
def heldout():
    """share in mask, pointing, deletion gain (pp) vs shifted-mask control, on the 200 held-out images."""
    model.eval(); sh, pt, gain = [], [], []; g = np.random.default_rng(0)
    for i in range(0, len(seg_te), 20):
        ps = seg_te[i:i + 20]; ims = [load(p) for p in ps]; x = X(ims)
        mk = torch.tensor(np.stack([load(mk_of(p), mask=True) for p in ps]), device=dev)
        tis = torch.tensor(np.stack([v5.get_valid_region(im) for im in ims]), device=dev)
        lg, maps = contrib_forward(x, POLYP)
        m28 = F.adaptive_avg_pool2d(mk.float().unsqueeze(1), 28).flatten(1)
        sh += ((maps * m28).sum(1) / (maps.sum(1) + 1e-8)).cpu().tolist()
        pt += (m28.gather(1, maps.argmax(1, keepdim=True)).squeeze(1) > 0.5).float().cpu().tolist()
        top = top15(maps, tis)
        dy, dx = g.integers(-60, 61, size=2)
        ctl = torch.roll(top, shifts=(int(dy), int(dx)), dims=(1, 2)) & tis
        xb = blur(x)
        p0 = torch.softmax(lg.float(), 1)[:, POLYP]
        ps_ = torch.softmax(contrib_forward(torch.where(top[:, None], xb, x), POLYP)[0].float(), 1)[:, POLYP]
        pc_ = torch.softmax(contrib_forward(torch.where(ctl[:, None], xb, x), POLYP)[0].float(), 1)[:, POLYP]
        gain += (100 * ((p0 - ps_) - (p0 - pc_))).cpu().tolist()
    return float(np.mean(sh)), 100 * float(np.mean(pt)), float(np.mean(gain))


acc0 = val_acc(); s0 = heldout()
print(f"start: val acc {acc0:.2f}% | held-out share {s0[0]:.3f} pointing {s0[1]:.1f}% deletion gain {s0[2]:+.2f} pp", flush=True)
log, best = [{"epoch": 0, "val_acc": acc0, "share": s0[0], "pointing": s0[1], "del_gain": s0[2]}], None
ckpt = f"artifacts_gvit2_base/lora_weights_gvit2_base_{args.tag}.pth"
steps = len(seg_tr) // args.bs
for ep in range(1, args.epochs + 1):
    model.train(); t0 = time.time(); rng.shuffle(seg_tr); tot = np.zeros(5)
    for s in range(steps):
        ps = seg_tr[s * args.bs:(s + 1) * args.bs]; fl = [rng.random() < 0.5 for _ in ps]
        ims = [load(p, f) for p, f in zip(ps, fl)]; x = X(ims)
        mk = torch.tensor(np.stack([load(mk_of(p), f, mask=True) for p, f in zip(ps, fl)]), device=dev)
        tis = torch.tensor(np.stack([v5.get_valid_region(im) for im in ims]), device=dev)
        yp = torch.full((len(ps),), POLYP, device=dev)
        lg, maps = contrib_forward(x, POLYP)
        m28 = F.adaptive_avg_pool2d(mk.float().unsqueeze(1), 28).flatten(1)
        l_mask = (1 - (maps * m28).sum(1) / (maps.sum(1) + 1e-8)).mean()
        xb = blur(x)
        l_del = torch.softmax(contrib_forward(torch.where(top15(maps, tis)[:, None], xb, x), POLYP)[0].float(), 1)[:, POLYP].mean()
        l_suf = F.cross_entropy(contrib_forward(torch.where(mk[:, None], x, xb), POLYP)[0].float(), yp, label_smoothing=0.1)
        kv = rng.sample(kv_tr, args.bs)
        lk, _ = contrib_forward(X([load(p, rng.random() < 0.5) for p, _ in kv]), POLYP)
        l_ce = F.cross_entropy(lk.float(), torch.tensor([y for _, y in kv], device=dev), label_smoothing=0.1)
        l_seg = F.cross_entropy(lg.float(), yp, label_smoothing=0.1)
        loss = l_ce + l_seg + args.lam_mask * l_mask + args.lam_del * l_del + args.lam_suf * l_suf
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        tot += [l_ce.item(), l_seg.item(), l_mask.item(), l_del.item(), l_suf.item()]
    acc = val_acc(); s1 = heldout(); ok = acc >= acc0 - 1.0
    log.append({"epoch": ep, "val_acc": acc, "share": s1[0], "pointing": s1[1], "del_gain": s1[2]})
    t = tot / steps
    print(f"epoch {ep}: CE {t[0]:.3f} seg {t[1]:.3f} mask {t[2]:.3f} del {t[3]:.3f} suf {t[4]:.3f} | val acc {acc:.2f}% | "
          f"share {s1[0]:.3f} pointing {s1[1]:.1f}% deletion gain {s1[2]:+.2f} pp | {'eligible' if ok else 'acc drop >1pt'} | "
          f"{time.time() - t0:.0f}s", flush=True)
    if ok and (best is None or s1[2] > best[0]):
        best = (s1[2], ep)
        torch.save({"state_dict": model.state_dict(), "classes": classes, "epochs_trained": ep, "best_val_acc": acc}, ckpt)
json.dump({"args": vars(args), "log": log, "selected": best[1] if best else None}, open(f"seg_faith_{args.tag}_log.json", "w"), indent=1)
print("SELECTED epoch", best[1] if best else None, "->", ckpt if best else "nothing saved")
