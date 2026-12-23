"""Real-time GViT explainable-AI player for endoscopy video.

Plays a video in a window and, every few frames, shows GViT's prediction (class probabilities) next to
its built-in explanation: the most relevant Gaussian spotlights drawn on the tissue.
Uses the final clean GViT video model (overlay-free, 2D+T).

Run from anywhere (Python with torch, timm, opencv):
    python realtime_demo/realtime_xai.py                       # best held-out test video, from t = 44 s
    python realtime_demo/realtime_xai.py --start 0 --seconds 120
    python realtime_demo/realtime_xai.py --video path/to/any.avi --save out.mp4
Press q in the window to quit.
"""
import argparse, importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # project folder: holds the main script and artifacts_gvit2_base/
os.chdir(ROOT)
sys.path.insert(0, ROOT)

ap = argparse.ArgumentParser(description="Real-time GViT XAI on an endoscopy video")
ap.add_argument("--video", default=os.path.join(HERE, "best_test_video_dyed_lifted_polyp.avi"))
ap.add_argument("--start", type=float, default=44.0, help="start time in seconds (best lesion segment is about 44-57 s)")
ap.add_argument("--seconds", type=float, default=30.0, help="how many seconds to play")
ap.add_argument("--every", type=int, default=3, help="explain every N-th frame (lower = smoother, needs a faster GPU)")
ap.add_argument("--explainer", default="gtok", choices=["gtok", "gxi"],
                help="gtok = GViT Gaussian/token attribution (built-in, fastest); gxi = Gradient x Input")
ap.add_argument("--top", type=float, default=0.2, help="show only the top share of tissue attribution (0-1)")
ap.add_argument("--save", default=None, help="optional .mp4 path to also record the panel")
ap.add_argument("--no-window", action="store_true", help="do not open a window (record only)")
args = ap.parse_args()

import torch
spec = importlib.util.spec_from_file_location("v5", os.path.join(ROOT, "gi_2d_3d_workstation_V5.py"))
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
v5.RUN_TAG = "clean"
meta = v5.MODEL_REGISTRY[next(d for d in v5.MODEL_REGISTRY if d.startswith("GViT-v2"))]
ckpt = v5.get_checkpoint_paths(meta, mode="2DT")[0]
if not os.path.exists(ckpt):
    sys.exit(f"Checkpoint not found: {ckpt}")
pl = v5.load_checkpoint_payload(ckpt)
classes = list(pl["classes"])
model = v5.UnifiedGI2D3DModel(meta["timm_name"], num_classes=len(classes), is_gvit=2, pretrained=False)
model.load_state_dict(pl["state_dict"], strict=False)
model = model.to(dev).eval()
print(f"GViT loaded on {dev} | classes: {classes}")
print(f"Video: {args.video} | start {args.start:.0f} s | explainer {args.explainer} | press q to quit")

recs = v5.run_video_xai(model, classes, args.video, dev, start_s=args.start, max_seconds=args.seconds,
                        every=args.every, explainer=args.explainer, model_name="GViT", out_mp4=args.save,
                        show=not args.no_window, show_top=args.top)
if recs:
    import numpy as np
    lat = np.array([r["latency_ms"] for r in recs])
    top = max(set(r["pred"] for r in recs), key=[r["pred"] for r in recs].count)
    print(f"Explained {len(recs)} frames | mean {lat.mean():.0f} ms per explained frame "
          f"({1000.0 / lat.mean():.1f} explanations/s) | most frequent prediction: {classes[top]}")
try:
    import cv2; cv2.destroyAllWindows()
except Exception:
    pass
