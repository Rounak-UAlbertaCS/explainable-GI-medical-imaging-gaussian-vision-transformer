"""Download open GI video datasets into ext_data/ (resumable). REAL-Colon: annotations + lesion_info for all
60 videos, frames for 2 polyp-containing videos per study (smallest archives), chosen from metadata only."""
import csv, io, json, os, subprocess, urllib.request
os.chdir(os.path.expanduser("~/mm803/ext_data"))
UA = {"User-Agent": "research-client"}
get = lambda u: json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read())
def wget(url, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(["wget", "-q", "-c", "--tries=20", "--timeout=60", "-O", out, url], check=False)
    print("got", out, f"{os.path.getsize(out)/1e9:.2f} GB" if os.path.exists(out) else "MISSING", flush=True)

# --- PolypDB (OSF)
o = get("https://api.osf.io/v2/nodes/pr7ms/files/osfstorage/")
for f in o["data"]:
    if f["attributes"]["name"] == "PolypDB.zip":
        wget(f["links"]["download"], "polypdb/PolypDB.zip")

# --- REAL-Colon (Figshare): metadata first, then the chosen frame archives
fs = {f["name"]: f for f in get("https://api.figshare.com/v2/articles/22202866")["files"]}
for n, f in fs.items():
    if n.endswith("_annotations.tar.gz") or n.endswith(".csv") or n.endswith(".md"):
        wget(f["download_url"], f"real-colon/{n}")
info = [n for n in fs if n.lower().startswith("lesion_info")]
poly_videos = set()
if info:
    rows = list(csv.DictReader(open(f"real-colon/{info[0]}", newline="", encoding="utf-8", errors="ignore")))
    vid_col = next(c for c in rows[0] if "video" in c.lower() or "unique" in c.lower())
    poly_videos = {r[vid_col].strip()[:7] for r in rows}
frames = {n[:7]: f for n, f in fs.items() if n.endswith("_frames.tar.gz")}
chosen = []
for study in ("001", "002", "003", "004"):
    cand = sorted([v for v in frames if v.startswith(study) and (not poly_videos or v in poly_videos)], key=lambda v: frames[v]["size"])
    chosen += cand[:2]
json.dump({"chosen_videos": chosen, "rule": "2 smallest polyp-containing videos per study, from lesion_info only"},
          open("real-colon/CHOSEN.json", "w"), indent=1)
print("REAL-Colon chosen:", chosen, f"{sum(frames[v]['size'] for v in chosen)/1e9:.1f} GB", flush=True)
for v in chosen:
    wget(frames[v]["download_url"], f"real-colon/{v}_frames.tar.gz")

# --- VIM-Polyp (Zenodo): colonoscopy videos only
z = get("https://zenodo.org/api/records/15388073")
for f in z["files"]:
    if f["key"] == "colonVideosWithLabels.zip":
        wget(f["links"]["self"], "vim-polyp/colonVideosWithLabels.zip")
print("ALL DOWNLOADS DONE", flush=True)
