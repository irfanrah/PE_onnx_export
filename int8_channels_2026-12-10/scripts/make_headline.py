"""Headline table: base PE old ONNX (baseline), base PE new ONNX, FT-PE INT8 rows; 10 runs each -> res/headline.md
PE rows come from ../limit_results_2026-12-01/idle (latency_limit.py), INT8 rows from res/limit_*.json (limit_repeat.py)."""
import json, os
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = O + "/../limit_results_2026-12-01/idle/"
ROWS = [(L + "pe_old.json", "**Baseline: PE** (zero-shot), old ONNX (NaN-guard attention), fp16", "1 call, 1/256/512"),
        (L + "pe_new.json", "**PE** (zero-shot), **new ONNX** (fused MHA), fp16", "1 call, 1/256/512"),
        (O + "/res/limit_p1-256-512_c512.json", "FT-PE INT8, same engine profile as the PE rows", "up to 512, 1/256/512"),
        (O + "/res/limit_p1-12-16_c16.json", "**FT-PE INT8 in production today**", "16, 1/12/16"),
        (O + "/res/limit_p1-16-16_c16.json", "**FT-PE INT8 proposed 1** (opt 16)", "16, 1/16/16"),
        (O + "/res/limit_p1-64-64_c64.json", "**FT-PE INT8 proposed 2** (64 per call)", "64, 1/64/64")]
def pm(d, f): return f"{d['mean']:{f}} ± {d['std']:{f}}"
base = None
out = ["<<T_HEAD>>", "| Method (TRT, H100) | Call size, engine min/opt/max | Max verified channels (p95 < 500 ms) | Mean ms | Std/tick ms | p95 ms | Max ms | fr/s | Gain |", "|---|---|---|---|---|---|---|---|---|"]
for path, lab, pat in ROWS:
    j = json.load(open(path)); a = j["aggregate"]; n = a["n"]; nr = len(j.get("runs") or j["repeats"])
    base = base or n["mean"]
    rng = f"{n['min']:.0f} in all {nr} runs" if n["min"] == n["max"] else f"range {n['min']:.0f}–{n['max']:.0f}"
    nn = f"{n['mean']:.0f} ± 0" if n["std"] == 0 else f"{n['mean']:.1f} ± {n['std']:.1f}"
    out.append(f"| {lab} | {pat} | {nn} ({rng}) | {pm(a['mean_ms'], '.2f')} | {a['std_ms']['mean']:.2f} | {pm(a['p95_ms'], '.2f')} | {pm(a['max_ms'], '.2f')} | {pm(a['fps_mean'], '.1f')} | {n['mean'] / base:.2f}x |")
open(f"{O}/res/headline.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
