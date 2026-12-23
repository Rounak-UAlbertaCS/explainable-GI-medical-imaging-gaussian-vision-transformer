"""Fair speed re-run: GPU, 10 warm-ups per method, then 20 rounds alternating method order; median ms per frame."""
import sys, json, time, numpy as np, torch
sys.argv = ["x"]; src = open("rt_bench.py").read().split("# ---- Test 1")[0]; exec(src)
dev = torch.device("cuda"); M = methods(dev); w = win_of(frames[0], 100); names = ["gvit", "gradcam", "gradcampp"]
for n in names:
    for _ in range(10):
        M[n](w)
t = {n: [] for n in names}
for r in range(20):
    for n in (names if r % 2 == 0 else names[::-1]):
        torch.cuda.synchronize(); t0 = time.time(); M[n](w); torch.cuda.synchronize(); t[n].append((time.time() - t0) * 1000)
res = {n: float(np.median(v)) for n, v in t.items()}; json.dump(res, open("rt_bench/speed_fair.json", "w"))
for n, v in res.items():
    print(f"{n:<10} median {v:6.1f} ms  {1000 / v:5.1f} fps")
