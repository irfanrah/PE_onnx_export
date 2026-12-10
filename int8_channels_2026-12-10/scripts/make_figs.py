"""Figures + result tables (markdown fragments) for the 2026-12-10 INT8 channel study."""
import glob, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = O + "/res"; F = O + "/figs"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"; C = ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left"})
L = {os.path.basename(p)[4:-5]: json.load(open(p)) for p in glob.glob(R + "/lat_*.json")}
T = {os.path.basename(p)[5:-5]: json.load(open(p)) for p in glob.glob(R + "/tick_*.json")}
M = {os.path.basename(p)[3:-5]: json.load(open(p)) for p in glob.glob(R + "/mp_*.json")}
X = json.load(open(R + "/xengine.json"))
row = lambda name, n: next(r for r in L[name]["rows"] if r["n"] == n)

# ---- fig 1: throughput vs frames per call; off-opt curve + tuned (opt-shape) points
fig, ax = plt.subplots(figsize=(7.2, 3.4))
base = [r for r in L["p1-512-512"]["rows"] if r["n"] < 512]
ax.plot([r["n"] for r in base], [r["fps"] for r in base], color=C[0], lw=2, marker="o", ms=4, label="batch size is not the engine's opt shape (engine 1/512/512)")
opt = [("p1-12-16", 12), ("p1-16-16", 16), ("p1-32-32", 32), ("p1-64-64", 64), ("p1-128-128", 128), ("p1-256-512", 256), ("p1-512-512", 512)]
xs = [n for _, n in opt]; ys = [row(e, n)["fps"] for e, n in opt]
ax.plot(xs, ys, color=C[1], lw=2, marker="s", ms=7, label="batch size = opt shape of its own engine")
for x, y in zip(xs, ys): ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", color=INK, fontsize=8)
ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512]); ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
ax.set_ylim(0, 1450); ax.set_xlabel("frames per TensorRT call (= channels per call in FPS2_T6)"); ax.set_ylabel("frames / s")
ax.set_title("FT-PE INT8 throughput by frames per call (H100, idle, median GPU time)"); ax.legend(frameon=False, loc="lower right", labelcolor=INK)
fig.tight_layout(); fig.savefig(F + "/fig1_throughput.png", dpi=200); plt.close(fig)

# ---- fig 2: channels within the 0.5 s tick
cfg = [("p1-12-16_c16", "production profile 1/12/16, 16 per call"), ("p1-12-16_c12", "production profile 1/12/16, 12 per call"),
       ("static12_c12", "research static-12 engine, 12 per call (padded)"), ("p1-16-16_c16", "profile 1/16/16, 16 per call"),
       ("p1-32-32_c32", "profile 1/32/32, 32 per call"), ("p1-64-64_c64", "profile 1/64/64, 64 per call"),
       ("p1-128-128_c128", "profile 1/128/128, 128 per call"), ("p1-256-512_c256", "profile 1/256/512, 256 per call"),
       ("p1-256-512_c512", "profile 1/256/512, up to 512 per call (off opt)"), ("p1-512-512_c512", "profile 1/512/512, up to 512 per call")]
fig, ax = plt.subplots(figsize=(7.2, 3.6)); v = [T[k]["limits"]["500"]["n"] for k, _ in cfg]; y = list(range(len(cfg)))[::-1]
ax.barh(y, v, height=0.62, color=C[0]); ax.set_yticks(y); ax.set_yticklabels([l for _, l in cfg], color=INK)
for yy, vv in zip(y, v): ax.text(vv + 6, yy, str(vv), va="center", color=INK, fontsize=8.5)
ax.set_xlim(0, 720); ax.grid(axis="y", visible=False); ax.set_xlabel("channels (2 frames/s each) encoded within the 0.5 s tick, p95")
ax.set_title("Channels inside the 0.5 s tick, one encoder stream (H100)", loc="right")
fig.tight_layout(); fig.savefig(F + "/fig2_channels.png", dpi=200); plt.close(fig)

# ---- fig 3: multi-process p95 latency
def mp(*tags):
    rows = [r for t in tags for r in M[t]["rows"]]; return sorted(rows, key=lambda r: r["channels"])
series = [("16 channels per process, opt 12 (production profile)", mp("p12-16_bt16", "p12-16_bt16_b")),
          ("16 channels per process, opt 16", mp("p16-16_bt16")), ("64 channels per process, opt 64", mp("p64_bt64", "p64_bt64_b"))]
fig, ax = plt.subplots(figsize=(7.2, 3.4)); CAP = 600
for (lab, rows), c, mk in zip(series, C, ["o", "s", "^"]):
    ok = [r for r in rows if r["p95_ms"] < 500]; bad = [r for r in rows if r["p95_ms"] >= 500]
    ax.plot([r["channels"] for r in ok], [r["p95_ms"] for r in ok], color=c, lw=2, marker=mk, ms=6, label=lab)
    ax.plot([r["channels"] for r in bad], [CAP - 15] * len(bad), color=c, lw=0, marker="x", ms=8, mew=2)
ax.axhline(500, color=INK2, lw=1, ls="--"); ax.text(20, 508, "0.5 s tick", color=INK2, fontsize=8)
ax.text(655, CAP - 60, "x = backlog\n(p95 > 0.9 s)", color=INK2, fontsize=8, va="center")
ax.set_ylim(0, CAP); ax.set_xlim(0, 720); ax.set_xlabel("total channels on the GPU (processes x channels per process)"); ax.set_ylabel("p95 latency per call, ms")
ax.set_title("Several service processes sharing the H100 (time-slicing, no MPS)"); ax.legend(frameon=False, loc="upper left", labelcolor=INK, bbox_to_anchor=(0, 0.8))
fig.tight_layout(); fig.savefig(F + "/fig3_multiproc.png", dpi=200); plt.close(fig)

# ---- markdown tables
out = []
out.append("<<T_OPT>>\n| frames per call | engine profile (min/opt/max) | median ms | p95 ms | frames/s | vs 1/12/16 engine at 16 |\n|---|---|---|---|---|---|")
ref = row("p1-12-16", 16)["fps"]
for e, n in [("static12", 12), ("p1-12-16", 12), ("p1-12-16", 16)] + opt[1:]:
    r = row(e, n); prof = "/".join(map(str, L[e]["profile"]))
    out.append(f"| {n} | {prof}{' (deployed research engine)' if e == 'static12' else ''} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | {r['fps']:.0f} | {r['fps']/ref:.2f}x |")
out.append("\n<<T_OFF>>\n| frames per call | " + " | ".join(["1/12/16", "1/16/16", "1/32/32", "1/64/64", "1/128/128", "1/256/512", "1/512/512"]) + " |\n|---|---|---|---|---|---|---|---|")
for n in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]:
    cells = []
    for e in ["p1-12-16", "p1-16-16", "p1-32-32", "p1-64-64", "p1-128-128", "p1-256-512", "p1-512-512"]:
        rr = [r for r in L[e]["rows"] if r["n"] == n]
        cells.append((f"**{rr[0]['fps']:.0f}**" if n == L[e]["profile"][1] else f"{rr[0]['fps']:.0f}") if rr else "")
    out.append(f"| {n} | " + " | ".join(cells) + " |")
out.append("\n<<T_TICK>>\n| configuration | calls per tick at the limit | channels, p95 < 500 ms | channels, p95 < 350 ms (70 % of the tick) | vs production profile at 16 per call |\n|---|---|---|---|---|")
b5 = T["p1-12-16_c16"]["limits"]["500"]["n"]
for k, lab in cfg:
    a, b = T[k]["limits"]["500"], T[k]["limits"]["350"]
    out.append(f"| {lab} | {a['calls']} | {a['n']} | {b['n']} | {a['n']/b5:.2f}x |")
out.append("\n<<T_MP>>\n| deployment | processes | total channels | median ms | p95 ms | max ms | state |\n|---|---|---|---|---|---|---|")
for lab, rows in series:
    for r in rows:
        out.append(f"| {lab} | {r['K']} | {r['channels']} | {r['median_ms']:.0f} | {r['p95_ms']:.0f} | {r['max_ms']:.0f} | {'ok' if r['p95_ms'] < 500 else 'backlog'} |")
r256 = M["p256_bt256"]["rows"]
for r in r256: out.append(f"| 256 channels per process, opt 256 | {r['K']} | {r['channels']} | {r['median_ms']:.0f} | {r['p95_ms']:.0f} | {r['max_ms']:.0f} | ok |")
out.append("\n<<T_PAR>>\n| engine profile | gate cos_video / mse_video vs fp32 | per-frame cos min vs fp32 (192 frames) | cos min / max abs diff vs deployed static-12 engine | activation memory GiB |\n|---|---|---|---|---|")
for e in ["p1-12-16", "p1-16-16", "p1-32-32", "p1-64-64", "p1-128-128", "p1-256-512", "p1-512-512"]:
    r = row(e, L[e]["profile"][1]); x = X[e]
    out.append(f"| {'/'.join(map(str, L[e]['profile']))} | {r['gate_cos_video']:.5f} / {r['gate_mse_video']:.2e} | {r['cos_min']:.5f} | {x['cos_min']:.6f} / {x['maxabs']:.1e} | {x['mem_gib']:.2f} |")
s = row("static12", 12); out.append(f"| 12/12/12 (deployed research engine) | {s['gate_cos_video']:.5f} / {s['gate_mse_video']:.2e} | {s['cos_min']:.5f} | reference | |")
open(O + "/res/tables.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
