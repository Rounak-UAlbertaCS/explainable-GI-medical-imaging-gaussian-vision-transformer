"""
Download a class-balanced sample of the HyperKvasir labelled videos from OSF (https://osf.io/mh9sj).

Videos are saved as <out>/<class>/<video id>.avi, so the clip preparer can use folder names as labels:
    python gi_2d_3d_workstation_V5.py --prepare-video-clips --videos hyper-kvasir-sample --out hyperkvasir-clips

Usage:
    python download_hyperkvasir_sample.py --out hyper-kvasir-sample --per-class 15
    python download_hyperkvasir_sample.py --dry-run            # show the selection and size only

Re-running resumes: files that are already complete are skipped.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import urllib.request

LABELED_VIDEOS = "https://api.osf.io/v2/nodes/mh9sj/files/osfstorage/5dfb57eaa95d73000939fc5b/"
UA = {"User-Agent": "python-client"}

# project class name -> (Organ, "Finding 1") rows in video-labels.csv
DEFAULT_CLASSES = {
    "dyed-lifted-polyps": [("Lower GI", "dyed lifted polyps")],
    "dyed-resection-margins": [("Lower GI", "dyed resection margins")],
    "polyps": [("Lower GI", "polyps")],
    "ulcerative-colitis": [("Lower GI", "colitis")],
    "normal-colon": [("Lower GI", "BBPS 2-3")],   # well-prepared colon with no labelled finding
}


def get_json(url):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"OSF request failed: {url}")


def list_files(url):
    nxt = url + "?page[size]=100"
    while nxt:
        d = get_json(nxt)
        for it in d["data"]:
            a = it["attributes"]
            if a["kind"] == "folder":
                yield from list_files(it["relationships"]["files"]["links"]["related"]["href"])
            else:
                yield {"name": a["name"], "size": int(a["size"] or 0), "download": it["links"]["download"]}
        nxt = d["links"].get("next")


def download(url, dest, size):
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return "skip"
    tmp = dest + ".part"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if size and os.path.getsize(tmp) != size:
                raise IOError("size mismatch")
            os.replace(tmp, dest)
            return "ok"
        except Exception as e:
            print(f"    retry {attempt + 1}: {e}", flush=True)
            time.sleep(3 + 5 * attempt)
    return "failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hyper-kvasir-sample")
    ap.add_argument("--per-class", type=int, default=15, help="videos per class (fewer if the class has fewer)")
    ap.add_argument("--max-gb", type=float, default=None,
                    help="optional size cap: drop videos (largest classes first) until the total fits; default no cap")
    ap.add_argument("--classes-json", default=None, help='optional JSON {"class": [["Lower GI", "polyps"], ...]}')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    classes = DEFAULT_CLASSES
    if args.classes_json:
        with open(args.classes_json) as f:
            classes = {k: [tuple(x) for x in v] for k, v in json.load(f).items()}

    print("Listing files on OSF ...", flush=True)
    files = {}
    for f in list_files(LABELED_VIDEOS):
        files[f["name"]] = f
    labels_file = files.get("video-labels.csv")
    if not labels_file:
        sys.exit("video-labels.csv not found on OSF")
    os.makedirs(args.out, exist_ok=True)
    download(labels_file["download"], os.path.join(args.out, "video-labels.csv"), labels_file["size"])
    with open(os.path.join(args.out, "video-labels.csv"), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    rng = random.Random(args.seed)
    plan = []
    for cls, keys in classes.items():
        cands = [r["Video file"] for r in rows if (r["Organ"], r["Finding 1"]) in keys and r["Video file"] + ".avi" in files]
        cands.sort()
        rng.shuffle(cands)
        for vid in cands[:args.per_class]:
            plan.append((cls, vid, files[vid + ".avi"]))

    # Respect the size budget by dropping videos round-robin from the largest classes
    def total_gb(p):
        return sum(f["size"] for _, _, f in p) / 1e9
    while args.max_gb is not None and total_gb(plan) > args.max_gb:
        counts = {}
        for c, _, _ in plan:
            counts[c] = counts.get(c, 0) + 1
        big = max(counts, key=lambda c: (counts[c], sum(f["size"] for cc, _, f in plan if cc == c)))
        idx = max(i for i, (c, _, _) in enumerate(plan) if c == big)
        plan.pop(idx)

    print(f"\nSelection (seed {args.seed}):")
    for cls in classes:
        sel = [f for c, _, f in plan if c == cls]
        print(f"  {cls:<24} {len(sel):>3} videos  {sum(f['size'] for f in sel) / 1e9:5.2f} GB")
    print(f"  {'TOTAL':<24} {len(plan):>3} videos  {total_gb(plan):5.2f} GB")
    with open(os.path.join(args.out, "sample_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "video", "bytes"])
        w.writerows([(c, v, fi["size"]) for c, v, fi in plan])
    if args.dry_run:
        return

    t0 = time.time()
    done_bytes = 0
    for k, (cls, vid, f) in enumerate(plan, start=1):
        os.makedirs(os.path.join(args.out, cls), exist_ok=True)
        status = download(f["download"], os.path.join(args.out, cls, vid + ".avi"), f["size"])
        done_bytes += f["size"]
        rate = done_bytes / 1e6 / max(1e-6, time.time() - t0)
        print(f"  [{k}/{len(plan)}] {cls}/{vid}.avi {f['size'] / 1e6:.0f} MB {status} ({rate:.1f} MB/s)", flush=True)
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {args.out}/")


if __name__ == "__main__":
    main()
