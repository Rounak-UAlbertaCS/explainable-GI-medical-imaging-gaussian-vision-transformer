"""CRLM -> axial slices (liver window L60 W200, 224x224 RGB) + tumour masks (all 'Tumor*' segments) + liver masks.
Patient split 70/15/15 (seed 0) fixed before any training. Output ext_data/crlm_slices/<pid>/{img,tum,liv}_<k>.png, split.json"""
import glob, json, os
import numpy as np, cv2, pydicom
SRC, OUT = "ext_data/crlm", "ext_data/crlm_slices"; os.makedirs(OUT, exist_ok=True)
pids = sorted(p for p in os.listdir(SRC) if os.path.isdir(f"{SRC}/{p}/ct") and os.path.isdir(f"{SRC}/{p}/seg"))
stats = {}
for pid in pids:
    try:
        cts = [pydicom.dcmread(f) for f in glob.glob(f"{SRC}/{pid}/ct/*.dcm")]
        cts.sort(key=lambda d: float(d.ImagePositionPatient[2]))
        uid2k = {d.SOPInstanceUID: k for k, d in enumerate(cts)}; z2k = {round(float(d.ImagePositionPatient[2]), 1): k for k, d in enumerate(cts)}
        seg = pydicom.dcmread(glob.glob(f"{SRC}/{pid}/seg/*.dcm")[0]); px = seg.pixel_array
        px = px[None] if px.ndim == 2 else px
        lab = {s.SegmentNumber: s.SegmentLabel.lower() for s in seg.SegmentSequence}
        H, W = cts[0].Rows, cts[0].Columns
        tum = np.zeros((len(cts), H, W), bool); liv = np.zeros_like(tum)
        for i, fg in enumerate(seg.PerFrameFunctionalGroupsSequence):
            sn = fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber; k = None
            try:
                k = uid2k.get(fg.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID)
            except Exception:
                pass
            if k is None:
                k = z2k.get(round(float(fg.PlanePositionSequence[0].ImagePositionPatient[2]), 1))
            if k is None:
                continue
            if "tumor" in lab[sn] or "tumour" in lab[sn]:
                tum[k] |= px[i] > 0
            elif lab[sn].startswith("liver"):
                liv[k] |= px[i] > 0
        os.makedirs(f"{OUT}/{pid}", exist_ok=True); n = 0
        for k, d in enumerate(cts):
            if not liv[k].any():
                continue          # keep liver-containing slices only
            hu = d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0))
            g = (np.clip((hu - (60 - 100)) / 200, 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(f"{OUT}/{pid}/img_{k:03d}.png", cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA))
            cv2.imwrite(f"{OUT}/{pid}/tum_{k:03d}.png", cv2.resize(tum[k].astype(np.uint8) * 255, (224, 224), interpolation=cv2.INTER_NEAREST))
            cv2.imwrite(f"{OUT}/{pid}/liv_{k:03d}.png", cv2.resize(liv[k].astype(np.uint8) * 255, (224, 224), interpolation=cv2.INTER_NEAREST))
            n += 1
        stats[pid] = dict(slices=n, tumour_slices=int(tum.any((1, 2)).sum()))
        print(pid, stats[pid], flush=True)
    except Exception as e:
        print(pid, "FAILED", e, flush=True)
ok = sorted(p for p in stats if stats[p]["tumour_slices"] > 0); rng = np.random.default_rng(0); rng.shuffle(ok)
a, b = int(0.7 * len(ok)), int(0.85 * len(ok))
json.dump(dict(train=ok[:a], val=ok[a:b], test=ok[b:], stats=stats), open(f"{OUT}/split.json", "w"), indent=1)
print("patients", len(ok), "train/val/test", a, b - a, len(ok) - b, "PREP DONE")
