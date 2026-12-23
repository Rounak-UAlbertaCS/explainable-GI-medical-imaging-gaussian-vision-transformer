"""Download TCIA Colorectal-Liver-Metastases (CC BY 4.0): every SEG series and the CT series each SEG references.
Output: ext_data/crlm/<PatientID>/{seg,ct}/*.dcm"""
import io, json, os, urllib.request, zipfile
import pydicom
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
OUT = "ext_data/crlm"; os.makedirs(OUT, exist_ok=True)
get = lambda q: urllib.request.urlopen(API + q, timeout=600).read()


def fetch(uid, dest):
    if os.path.isdir(dest) and os.listdir(dest):
        return
    os.makedirs(dest, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(get(f"getImage?SeriesInstanceUID={uid}"))).extractall(dest)


series = json.loads(get("getSeries?Collection=Colorectal-Liver-Metastases"))
segs = [s for s in series if s["Modality"] == "SEG"]
print("SEG series:", len(segs), "CT series:", sum(s["Modality"] == "CT" for s in series), flush=True)
for i, s in enumerate(segs):
    pid = s["PatientID"]; d = f"{OUT}/{pid}"
    try:
        fetch(s["SeriesInstanceUID"], f"{d}/seg")
        f = [x for x in os.listdir(f"{d}/seg") if x.endswith(".dcm")][0]
        ref = pydicom.dcmread(f"{d}/seg/{f}", stop_before_pixels=True).ReferencedSeriesSequence[0].SeriesInstanceUID
        fetch(ref, f"{d}/ct")
        print(i, pid, len(os.listdir(f"{d}/ct")), flush=True)
    except Exception as e:
        print(i, pid, "FAILED", e, flush=True)
print("CRLM DOWNLOAD DONE")
