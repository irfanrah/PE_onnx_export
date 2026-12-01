"""Markdown tables from batch_sweep.py JSON results in a directory."""
import glob
import json
import os
import sys

ORDER = ["pe_old", "pe_new", "ftpe_fp16", "int8_deployed", "int8_oproj"]


def main():
    d = sys.argv[1]
    R = {}
    for f in glob.glob(os.path.join(d, "*.json")):
        j = json.load(open(f)); R[j["name"]] = j
    names = [n for n in ORDER if n in R] + sorted(set(R) - set(ORDER))
    sizes = sorted({r["n"] for j in R.values() for r in j["rows"]})
    rows = {n: {r["n"]: r for r in R[n]["rows"]} for n in names}

    print("## Throughput, frames/s (median GPU time per call; min-based in parentheses)\n")
    print("| frames/call | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for n in sizes:
        cells = []
        for m in names:
            r = rows[m].get(n)
            cells.append(f"{r['fps_median']:.0f} ({r['fps_min']:.0f})" if r else "")
        print(f"| {n} | " + " | ".join(cells) + " |")

    print("\n## Latency per call, ms (median / min)\n")
    print("| frames/call | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for n in sizes:
        cells = []
        for m in names:
            r = rows[m].get(n)
            cells.append(f"{r['median_ms']:.2f} / {r['min_ms']:.2f}" if r else "")
        print(f"| {n} | " + " | ".join(cells) + " |")

    print("\n## Saturation (first batch size within 3 % of the best median throughput)\n")
    print("| engine | best fr/s | at N | saturated from N | fr/s at N=1 |")
    print("|---|---|---|---|---|")
    for m in names:
        rs = R[m]["rows"]
        best = max(r["fps_median"] for r in rs); bn = next(r["n"] for r in rs if r["fps_median"] == best)
        sat = next(r["n"] for r in rs if r["fps_median"] >= 0.97 * best)
        print(f"| {m} | {best:.0f} | {bn} | {sat} | {rs[0]['fps_median']:.0f} |")

    print("\n## Parity vs fp32 PyTorch reference (identical at every batch size unless noted)\n")
    print("| engine | batch sizes | cos_all min / mean | MSE all | coco cos min | cctv cos min | random cos mean | gate cos_video (bench) | gate mse_video | max |Δ| across batch sizes |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in names:
        rs = R[m]["rows"]
        p = [r["parity"] for r in rs]
        inv = max(r["batch_invariance_maxabs"] for r in rs)
        cmin = min(x["all"]["cos_min"] for x in p); cmax = max(x["all"]["cos_min"] for x in p)
        same = (cmax - cmin) < 1e-6
        cos_txt = f"{cmin:.5f} / {p[0]['all']['cos_mean']:.5f}" if same else f"{cmin:.5f}..{cmax:.5f} / {p[0]['all']['cos_mean']:.5f}"
        print(f"| {m} | {rs[0]['n']}..{rs[-1]['n']} | {cos_txt} | {p[0]['all']['mse_mean']:.2e} | "
              f"{p[0]['coco']['cos_min']:.5f} | {p[0]['cctv']['cos_min']:.5f} | {p[0]['random']['cos_mean']:.5f} | "
              f"{p[0]['bench_video']['cos_video_mean']:.5f} | {p[0]['bench_video']['mse_video_mean']:.2e} | {inv:.1e} |")


if __name__ == "__main__":
    main()
