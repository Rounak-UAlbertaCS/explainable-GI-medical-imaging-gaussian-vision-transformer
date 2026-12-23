import json, urllib.request, ssl
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-client"}), timeout=60) as r:
        return json.loads(r.read())
gb = lambda b: f"{b/1e9:.2f} GB"
try:
    a = get("https://api.figshare.com/v2/articles/22202866")
    fs = a["files"]; print("REAL-Colon:", a.get("license", {}).get("name"), "| files", len(fs), "| total", gb(sum(f["size"] for f in fs)))
    for f in fs[:6] + fs[-3:]:
        print("   ", f["name"], gb(f["size"]))
except Exception as e:
    print("REAL-Colon error", e)
try:
    z = get("https://zenodo.org/api/records/15388073")
    fs = z["files"]; print("VIM-Polyp:", z["metadata"].get("license", {}).get("id"), "| files", len(fs), "| total", gb(sum(f["size"] for f in fs)))
    for f in fs[:8]:
        print("   ", f["key"], gb(f["size"]))
except Exception as e:
    print("VIM-Polyp error", e)
try:
    o = get("https://api.osf.io/v2/nodes/pr7ms/files/osfstorage/")
    for f in o["data"][:10]:
        at = f["attributes"]; print("PolypDB:", at["kind"], at["name"], gb(at.get("size") or 0))
except Exception as e:
    print("PolypDB error", e)
try:
    g = get("https://api.github.com/repos/dashishi/LDPolypVideo-Benchmark/readme")
    import base64; t = base64.b64decode(g["content"]).decode("utf-8", "ignore")
    print("LDPolypVideo README links:"); [print("   ", l.strip()[:160]) for l in t.splitlines() if "http" in l][:10]
except Exception as e:
    print("LDPolypVideo error", e)
