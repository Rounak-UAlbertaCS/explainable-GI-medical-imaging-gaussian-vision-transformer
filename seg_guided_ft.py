"""Explanation-guided fine-tuning of the 2D GViT ("right for the right reasons", Ross et al., 2017).

Starts from the clean 2D GViT and trains with
    loss = CE(Kvasir v2 batch)  +  CE(Kvasir-SEG batch, class 'polyps')  +  lam * (1 - in-mask share)
where in-mask share = fraction of GViT's BUILT-IN Gaussian-kernel attribution (token gradient x input, splatted
through the learned kernels onto the 28x28 grid) that falls inside the expert polyp mask. The attribution is
computed with create_graph=True, so the model learns to put its own explanation on the lesion.

Data: Kvasir-SEG split 800 train / 200 held-out (fixed seed, by image); Kvasir v2 'kvasir-split' train for CE,
'kvasir-split' val for accuracy. Model selection: highest held-out in-mask share among epochs whose Kvasir val
accuracy is within 1.0 point of the starting model. Output: artifacts_gvit2_base/lora_weights_gvit2_base_seg.pth
(same payload format as gi_2d_3d_workstation_V5.py, so --warm-2d-tag seg works for the video model).
Usage: CUDA_VISIBLE_DEVICES=N python seg_guided_ft.py [--lam 1.0 --epochs 6]
"""
import argparse, glob, importlib.util, json, os, random, sys, time
import numpy as np, cv2, torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--bs", type=int, default=6)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--tag", default="seg")
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py")
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda")
torch.manual_seed(0); random.seed(0); np.random.seed(0)
meta = v5.MODEL_REGISTRY[next(k for k in v5.MODEL_REGISTRY if k.startswith("GViT-v2"))]
pl = v5.load_checkpoint_payload("artifacts_gvit2_base/lora_weights_gvit2_base_clean.pth")
classes = list(pl["classes"]); POLYP = classes.index("polyps")
model = v5.UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(classes), is_gvit=2, pretrained=True)
msd = model.state_dict()
model.load_state_dict({k: v for k, v in pl["state_dict"].items() if k in msd and msd[k].shape == v.shape}, strict=False)
model = model.to(dev)
for _m in model.modules():                       # double backward is not implemented for fused/flash attention
    if hasattr(_m, "fused_attn"):
        _m.fused_attn = False
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)


def load_img(p, flip=False):
    im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    im = v5.clean_frame(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA))
    return im[:, ::-1].copy() if flip else im


def load_mask(p, flip=False):
    m = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_NEAREST) > 127
    return m[:, ::-1].copy() if flip else m


seg_imgs = sorted(glob.glob("ext_data/kvasir-seg/Kvasir-SEG/images/*.jpg"))
rng = random.Random(0); rng.shuffle(seg_imgs)
seg_tr, seg_te = seg_imgs[:800], seg_imgs[800:]
json.dump({"train": [os.path.basename(p) for p in seg_tr], "heldout": [os.path.basename(p) for p in seg_te]},
          open(f"seg_split_{args.tag}.json", "w"))
mask_of = lambda p: p.replace("/images/", "/masks/")
kv_tr = [(p, classes.index(c)) for c in classes for p in glob.glob(f"kvasir-split/train/{c}/*.jpg")]
kv_va = [(p, classes.index(c)) for c in classes for p in glob.glob(f"kvasir-split/val/{c}/*.jpg")]


def batch_x(imgs):
    return torch.stack([v5.rgb_to_tensor(i) for i in imgs]).to(dev)


def builtin_attr(x, target, create_graph):
    """GViT built-in attribution on the 28x28 grid: |sum_c token * dlogit/dtoken| splatted by the kernels."""
    store = {}
    h = model.core.patch_embed.register_forward_hook(lambda m, i, o: store.__setitem__("t", o))
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        tok = store["t"]
        g, = torch.autograd.grad(logits[:, target].float().sum(), tok, create_graph=create_graph)
    finally:
        h.remove()
    rel = (tok.float() * g.float()).sum(-1).abs()                                   # (B, 196)
    w = model.core.patch_embed.cached_weights.float()                               # (B, 196, 784)
    return torch.bmm(rel.unsqueeze(1), w).squeeze(1), logits                        # (B, 784)


def in_mask_share(maps, masks):
    m28 = F.adaptive_avg_pool2d(masks.float().unsqueeze(1), 28).flatten(1)          # (B, 784)
    return (maps * m28).sum(1) / (maps.sum(1) + 1e-8)


@torch.no_grad()
def kv_val_acc():
    model.eval(); ok = 0
    for i in range(0, len(kv_va), 64):
        chunk = kv_va[i:i + 64]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr = model(batch_x([load_img(p) for p, _ in chunk])).argmax(1).cpu().numpy()
        ok += int((pr == np.array([y for _, y in chunk])).sum())
    return 100.0 * ok / len(kv_va)


def heldout_share():
    model.eval(); shares, hits = [], []
    for i in range(0, len(seg_te), 16):
        ps = seg_te[i:i + 16]
        x = batch_x([load_img(p) for p in ps]); mk = torch.tensor(np.stack([load_mask(mask_of(p)) for p in ps]), device=dev)
        maps, _ = builtin_attr(x, POLYP, create_graph=False)
        shares += in_mask_share(maps.detach(), mk).cpu().tolist()
        m28 = F.adaptive_avg_pool2d(mk.float().unsqueeze(1), 28).flatten(1)
        hits += (m28.gather(1, maps.argmax(1, keepdim=True)).squeeze(1) > 0.5).float().cpu().tolist()
    return float(np.mean(shares)), 100.0 * float(np.mean(hits))


acc0 = kv_val_acc(); sh0, hit0 = heldout_share()
print(f"start: Kvasir val acc {acc0:.2f}% | held-out in-mask share {sh0:.3f} | pointing {hit0:.1f}%", flush=True)
log = [{"epoch": 0, "val_acc": acc0, "share": sh0, "pointing": hit0}]
best = None
ckpt = f"artifacts_gvit2_base/lora_weights_gvit2_base_{args.tag}.pth"
steps = len(seg_tr) // args.bs
for ep in range(1, args.epochs + 1):
    model.train(); t0 = time.time(); rng.shuffle(seg_tr); tot = [0.0, 0.0, 0.0]
    for s in range(steps):
        ps = seg_tr[s * args.bs:(s + 1) * args.bs]
        fl = [rng.random() < 0.5 for _ in ps]
        xs = batch_x([load_img(p, f) for p, f in zip(ps, fl)])
        mk = torch.tensor(np.stack([load_mask(mask_of(p), f) for p, f in zip(ps, fl)]), device=dev)
        kv = rng.sample(kv_tr, 2 * args.bs)
        xk = batch_x([load_img(p, rng.random() < 0.5) for p, _ in kv]); yk = torch.tensor([y for _, y in kv], device=dev)
        maps, ls = builtin_attr(xs, POLYP, create_graph=True)
        l_mask = (1.0 - in_mask_share(maps, mk)).mean()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l_ce = F.cross_entropy(model(xk).float(), yk, label_smoothing=0.1)
        l_seg = F.cross_entropy(ls.float(), torch.full((len(ps),), POLYP, device=dev), label_smoothing=0.1)
        loss = l_ce + l_seg + args.lam * l_mask
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        tot[0] += l_ce.item(); tot[1] += l_seg.item(); tot[2] += l_mask.item()
    acc = kv_val_acc(); sh, hit = heldout_share()
    log.append({"epoch": ep, "val_acc": acc, "share": sh, "pointing": hit})
    ok = acc >= acc0 - 1.0
    print(f"epoch {ep}: CE {tot[0]/steps:.3f} segCE {tot[1]/steps:.3f} mask {tot[2]/steps:.3f} | val acc {acc:.2f}% | "
          f"held-out share {sh:.3f} pointing {hit:.1f}% | {'eligible' if ok else 'acc drop >1pt'} | {time.time()-t0:.0f}s", flush=True)
    if ok and (best is None or sh > best[0]):
        best = (sh, ep)
        torch.save({"state_dict": model.state_dict(), "classes": classes, "epochs_trained": ep, "best_val_acc": acc}, ckpt)
json.dump({"args": vars(args), "log": log, "selected_epoch": best[1] if best else None}, open(f"seg_ft_{args.tag}_log.json", "w"), indent=1)
print("SELECTED epoch", best[1] if best else None, "->", ckpt if best else "nothing saved (accuracy dropped every epoch)")
