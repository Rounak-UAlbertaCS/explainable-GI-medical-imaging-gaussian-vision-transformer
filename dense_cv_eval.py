"""Dense whole-video evaluation with the 5 CV fold models (GViT-v2, tags cv0..cv4).
OOF: each non-test video is scored only by the fold model that did NOT train on it (N clips over the whole video).
Rule (mean / confidence) is chosen on OOF, then applied once to the test videos with the 5-model ensemble.
Usage: python dense_cv_eval.py [n_clips]"""
import csv, glob, importlib.util, os, sys
import numpy as np, torch
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 40
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py")
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda")
meta = v5.MODEL_REGISTRY[next(d for d in v5.MODEL_REGISTRY if d.startswith("GViT-v2"))]

def load(k):
    v5.RUN_TAG = f"cv{k}"
    pl = v5.load_checkpoint_payload(v5.get_checkpoint_paths(meta, mode="2DT")[0])
    m = v5.UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(pl["classes"]), is_gvit=2, pretrained=False)
    m.load_state_dict(pl["state_dict"], strict=False)
    return m.to(dev).eval(), list(pl["classes"])

def clips(vid, cls):
    cl = v5._read_candidate_clips(os.path.join("hyper-kvasir-sample", cls, vid + ".avi"), N, 12, 6)
    return [[v5.clean_frame(f[:, :, ::-1].copy()) for f in fr] for _, fr in cl]

def probs(model, cl):
    out = []
    with torch.no_grad(), v5._amp_ctx(dev):
        for i in range(0, len(cl), 4):
            x = torch.cat([v5.mv_tensor(c, dev) for c in cl[i:i + 4]], 0)
            out.append(torch.softmax(model(x).float(), 1).cpu().numpy())
    return np.concatenate(out, 0)

MERGE = "--merge-dyed" in sys.argv   # 4-class view: dyed-lifted + dyed-resection counted as one "dyed" class


def lab(c):
    return "dyed" if MERGE and c.startswith("dyed") else c


def agg(P, rule):
    if MERGE:
        idx = [i for i, c in enumerate(classes) if c.startswith("dyed")]
        P = P.copy()
        P[:, idx[0]] = P[:, idx].sum(1)
        P[:, idx[1:]] = 0
    if rule == "confidence":
        w = P.max(1) ** 2
        return (P * w[:, None]).sum(0) / w.sum()
    return P.mean(0)

rows = [r for r in csv.DictReader(open("hyperkvasir-clips/video_split_manifest.csv", newline=""))]
fold_of = {}
for k in range(5):
    for d in glob.glob(f"cv/fold{k}/val/*/*_c00"):
        fold_of[os.path.basename(d)[:-4]] = k
test = [(r["video"], r["class"]) for r in rows if r["split"].strip() == "test"]
models = [load(k) for k in range(5)]
classes = models[0][1]
rules = ("mean", "confidence")
oof = {r: [] for r in rules}
for vid, cls in [(r["video"], r["class"]) for r in rows if r["split"].strip() != "test"]:
    cl = clips(vid, cls)
    if not cl or vid not in fold_of:
        continue
    P = probs(models[fold_of[vid]][0], cl)
    for r in rules:
        oof[r].append(int(lab(classes[int(np.argmax(agg(P, r)))]) == lab(cls)))
best = max(rules, key=lambda r: np.mean(oof[r]))
for r in rules:
    print(f"OOF (CV, {len(oof[r])} videos, {N} clips/video) rule={r}: {100 * np.mean(oof[r]):.1f}%")
hits = {r: 0 for r in rules}
for vid, cls in test:
    cl = clips(vid, cls)
    P = np.mean([probs(m, cl) for m, _ in models], axis=0)
    for r in rules:
        hits[r] += int(lab(classes[int(np.argmax(agg(P, r)))]) == lab(cls))
for r in rules:
    print(f"TEST 5-fold ensemble rule={r}: {100 * hits[r] / len(test):.1f}% ({hits[r]}/{len(test)})")
print(f"OOF-SELECTED rule={best}: CV {100 * np.mean(oof[best]):.1f}% -> TEST {100 * hits[best] / len(test):.1f}%")
