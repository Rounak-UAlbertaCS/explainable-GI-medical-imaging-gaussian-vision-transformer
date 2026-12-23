"""Top-Gaussian demo: on every PolypGen sequence frame (single image), does GViT's most important Gaussian sit on the expert-marked polyp?
hit = mask value at the top Gaussian's centre; chance = polyp area / image area. Video shows 124 evenly sampled frames."""
import glob, json, os, subprocess, importlib.util, numpy as np, cv2, torch
spec = importlib.util.spec_from_file_location("v5", "gi_2d_3d_workstation_V5.py"); v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
dev = torch.device("cuda")
pl = v5.load_checkpoint_payload("artifacts_gvit2_base/lora_weights_2dt_gvit2_base_segdelt5.pth"); cls = list(pl["classes"])
G = v5.UnifiedGI2D3DModel("vit_base_patch16_224", num_classes=len(cls), is_gvit=2, pretrained=True, additive=True)
sd = G.state_dict(); G.load_state_dict({k: v for k, v in pl["state_dict"].items() if k in sd and sd[k].shape == v.shape}, strict=False); G = G.to(dev).eval(); GP = cls.index("polyps")
yy, xx = np.mgrid[0:28, 0:28] * 8 + 4.0
R = []
for s in sorted(glob.glob("ext_data/shared_data/**/polypgen_seq/seq*", recursive=True), key=lambda p: int(p.rsplit("seq", 1)[1])):
    for ip, mp in zip(sorted(glob.glob(f"{s}/images/*")), sorted(glob.glob(f"{s}/masks/*"))):
        m = cv2.resize(cv2.imread(mp, cv2.IMREAD_GRAYSCALE), (224, 224), interpolation=cv2.INTER_NEAREST) > 127
        if not m.any(): continue
        im = v5.clean_frame(cv2.resize(cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA))
        with torch.no_grad(), v5._amp_ctx(dev):
            G(v5.mv_tensor([im], dev))
        c = G.kernel_contributions(GP).detach().float().cpu().numpy()[-1]; w = G.core.patch_embed.cached_weights.float().cpu().numpy()[-1]
        k = int(np.argmax(c)); wk = np.maximum(w[k].reshape(28, 28), 0); wk = wk / (wk.sum() + 1e-12)
        mx, my = (wk * xx).sum(), (wk * yy).sum(); cov = np.array([[(wk * (xx - mx) ** 2).sum(), (wk * (xx - mx) * (yy - my)).sum()],
                                                                   [(wk * (xx - mx) * (yy - my)).sum(), (wk * (yy - my) ** 2).sum()]])
        R.append(dict(seq=os.path.basename(s), ip=ip, mp=mp, hit=bool(m[min(int(my), 223), min(int(mx), 223)]), chance=float(m.mean()), mx=mx, my=my, cov=cov.tolist()))
hit = np.mean([r["hit"] for r in R]); ch = np.mean([r["chance"] for r in R])
json.dump(dict(n=len(R), hit=hit, chance=ch), open("demo_topgauss.json", "w")); print("frames", len(R), "hit", hit, "chance", ch, "ratio", hit / ch, flush=True)

def put(img, txt, x, y, s=0.55, col=(30, 30, 30), bg=None, th=1):
    (tw, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, th)
    if bg is not None: cv2.rectangle(img, (x - 5, y - h - 7), (x + tw + 5, y + 7), bg, -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)
S = [R[i] for i in np.linspace(0, len(R) - 1, 124).astype(int)]; W, H = 1340, 760; frames = []; nh = 0; cs = 0
for n, r in enumerate(S):
    im = cv2.resize(cv2.cvtColor(cv2.imread(r["ip"]), cv2.COLOR_BGR2RGB), (520, 520)); m = cv2.resize(cv2.imread(r["mp"], cv2.IMREAD_GRAYSCALE), (520, 520)) > 127
    f = 520 / 224; cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cnt, -1, (0, 255, 0), 2)
    ev, evec = np.linalg.eigh(np.array(r["cov"])); ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
    ax = (int(max(np.sqrt(max(ev[1], 1)) * 1.5 * f, 8)), int(max(np.sqrt(max(ev[0], 1)) * 1.5 * f, 8))); col = (255, 140, 0)
    ov = im.copy(); cv2.ellipse(ov, (int(r["mx"] * f), int(r["my"] * f)), ax, ang, 0, 360, col, -1); im = cv2.addWeighted(ov, 0.35, im, 0.65, 0)
    cv2.ellipse(im, (int(r["mx"] * f), int(r["my"] * f)), ax, ang, 0, 360, col, 3, cv2.LINE_AA); cv2.circle(im, (int(r["mx"] * f), int(r["my"] * f)), 6, (255, 255, 255), -1)
    nh += r["hit"]; cs += r["chance"]
    for rep in range(2):
        img = np.full((H, W, 3), 247, np.uint8); img[90:610, 30:550] = im
        put(img, "Does GViT's single most important Gaussian land on the polyp?", 30, 40, 0.8, (20, 33, 61), None, 2)
        put(img, f"PolypGen test frames (single images), {r['seq']}   green = expert polyp outline, orange = GViT's top Gaussian", 30, 72, 0.5, (90, 95, 105))
        put(img, "ON THE POLYP" if r["hit"] else "off the polyp", 590, 140, 1.0, (255, 255, 255), (46, 125, 91) if r["hit"] else (150, 150, 150), 2)
        put(img, f"Frames shown: {n + 1}", 590, 220, 0.75); put(img, f"Top Gaussian on the polyp: {100 * nh / (n + 1):.1f}%", 590, 270, 0.85, (235, 120, 20), None, 2)
        put(img, f"Chance (polyp area share): {100 * cs / (n + 1):.1f}%", 590, 315, 0.75, (90, 95, 105), None, 2)
        bx = 590; cv2.rectangle(img, (bx, 360), (bx + 600, 395), (225, 225, 230), -1); cv2.rectangle(img, (bx, 360), (bx + int(600 * nh / (n + 1)), 395), (235, 120, 20), -1)
        cv2.rectangle(img, (bx, 410), (bx + 600, 445), (225, 225, 230), -1); cv2.rectangle(img, (bx, 410), (bx + int(600 * cs / (n + 1)), 445), (150, 150, 150), -1)
        put(img, "GViT top Gaussian", bx + 610, 386, 0.55); put(img, "chance", bx + 610, 436, 0.55)
        put(img, "The model's own explanation: no post-hoc heatmap needed to say where it looked.", 590, 500, 0.6, (46, 125, 91), None, 2)
        put(img, f"All {len(R)} PolypGen frames with a polyp: top Gaussian on the polyp {100 * hit:.1f}% vs {100 * ch:.1f}% chance (about {hit / ch:.1f}x).  Still images; on video, pointing was not significant.",
            30, H - 40, 0.55, (200, 90, 20), None, 2)
        frames.append(img)
fn = "demo_topgauss.mp4"; vw = cv2.VideoWriter(fn + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 8, (W, H))
for fr in frames: vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
vw.release(); subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", fn + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", fn]); os.remove(fn + ".raw.mp4")
print("video sec", len(frames) / 8)
