import json
s = json.load(open("rt_jitter/stats.json"))["summary"]
for c, d in s.items():
    print(f"{c:<22}", "  ".join(f"{m}={d[m]:.3f}" for m in ("corr", "jump_px", "flicker", "faith_gain_pp", "latency_ms", "lag_ms")))
