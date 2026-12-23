"""
Build 5-fold cross-validation folds BY VIDEO for 2D+T (the test videos are never touched).

  cv/fold{k}/train/<class>/<clip>  -> symlinks to SELECTED clips (hyperkvasir-clips-selcv/train) of videos in the other folds
  cv/fold{k}/val/<class>/<clip>    -> symlinks to the ORIGINAL 8 clips (hyperkvasir-clips/{train,val}) of videos in fold k
  cv/fold{k}/test                  -> symlink to hyperkvasir-clips/test

Usage: python make_cv_folds.py [--k 5] [--seed 0]
"""
import argparse
import csv
import glob
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--manifest", default="hyperkvasir-clips/video_split_manifest.csv")
ap.add_argument("--selected", default="hyperkvasir-clips-selcv")
ap.add_argument("--original", default="hyperkvasir-clips")
ap.add_argument("--out", default="cv")
a = ap.parse_args()

root = os.path.abspath(".")
rows = list(csv.DictReader(open(a.manifest, newline="")))
by_cls = {}
for r in rows:
    if r["split"].strip() != "test":
        by_cls.setdefault(r["class"], []).append(r["video"])
rng = random.Random(a.seed)
fold_of = {}
for cls in sorted(by_cls):
    vids = sorted(by_cls[cls])
    rng.shuffle(vids)
    for i, v in enumerate(vids):
        fold_of[v] = (cls, i % a.k)


def norm(s):
    out = "".join(ch if ch.isalnum() else "-" for ch in s.strip().lower())
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-")


for k in range(a.k):
    fdir = os.path.join(a.out, f"fold{k}")
    n_tr = n_va = 0
    for v, (cls, f) in sorted(fold_of.items()):
        if f == k:      # validation: original, unselected clips
            src = [p for sp in ("train", "val") for p in glob.glob(os.path.join(a.original, sp, cls, f"{norm(v)}_c*"))]
            split = "val"
        else:           # training: confidence-selected clips
            src = glob.glob(os.path.join(a.selected, "train", cls, f"{norm(v)}_c*"))
            split = "train"
        dst_dir = os.path.join(fdir, split, cls)
        os.makedirs(dst_dir, exist_ok=True)
        for s in sorted(src):
            dst = os.path.join(dst_dir, os.path.basename(s))
            if not os.path.exists(dst):
                os.symlink(os.path.join(root, s), dst)
            if split == "train":
                n_tr += 1
            else:
                n_va += 1
    test_link = os.path.join(fdir, "test")
    if not os.path.exists(test_link):
        os.symlink(os.path.join(root, a.original, "test"), test_link)
    vids_k = sum(1 for _, (c, f) in fold_of.items() if f == k)
    print(f"fold{k}: train {n_tr} selected clips | val {n_va} clips from {vids_k} videos")
