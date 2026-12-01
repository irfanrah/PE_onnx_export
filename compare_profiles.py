"""Compare two trtexec --exportProfile dumps by kernel family (name-based, works for engines
built without detailed profiling verbosity).

    python compare_profiles.py prof_a.json prof_b.json [--labels A B]
"""
import argparse
import collections
import json
import re


def family(name):
    n = name
    if "_gemm_mha" in n or "fmha" in n.lower() or "MHA" in n:
        return "fused MHA"
    if n.startswith("Reformatting") or "Reformat" in n:
        return "reformat copy"
    if "MatMul_2" in n and "attn" in n:
        return "attn out_proj GEMM"
    if re.search(r"(q_proj|k_proj|v_proj)", n):
        return "qkv_proj GEMM"
    if "c_fc" in n:
        return "mlp c_fc GEMM"
    if "c_proj" in n:
        return "mlp c_proj GEMM"
    if "Conv" in n:
        return "conv stem"
    if "attn_pool" in n:
        return "attn pool"
    if n.startswith("__myl") or "Cast" in n or "Mean" in n or "Mul" in n or "Add" in n or "Resh" in n or "Tran" in n:
        return "elementwise/LN/RoPE (myelin)"
    if "QuantizeLinear" in n or "Dequantize" in n:
        return "quantize"
    return "other"


def load(p):
    d = json.load(open(p))
    rows = [r for r in d if "name" in r and "averageMs" in r]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--top", type=int, default=12)
    x = ap.parse_args()
    A, B = load(x.a), load(x.b)
    fa, fb = collections.Counter(), collections.Counter()
    na, nb = collections.Counter(), collections.Counter()
    for r in A:
        fa[family(r["name"])] += r["averageMs"]; na[family(r["name"])] += 1
    for r in B:
        fb[family(r["name"])] += r["averageMs"]; nb[family(r["name"])] += 1
    ta, tb = sum(fa.values()), sum(fb.values())
    print(f"{'family':32s} {x.labels[0]:>18s} {x.labels[1]:>18s} {'delta ms':>9s}")
    for k in sorted(set(fa) | set(fb), key=lambda k: -(fa[k] + fb[k])):
        print(f"{k:32s} {fa[k]:8.3f} ms ({na[k]:3d}) {fb[k]:8.3f} ms ({nb[k]:3d}) {fb[k]-fa[k]:+9.3f}")
    print(f"{'TOTAL (sum of layers)':32s} {ta:8.3f} ms ({len(A):3d}) {tb:8.3f} ms ({len(B):3d}) {tb-ta:+9.3f}")
    # biggest individual differences by name (names differ between engines, so match by family+order)
    print(f"\ntop {x.top} layers of {x.labels[1]} not in {x.labels[0]} (by name):")
    an = {r["name"] for r in A}
    for r in sorted([r for r in B if r["name"] not in an], key=lambda r: -r["averageMs"])[:x.top]:
        print(f"  {r['averageMs']:7.3f} ms  {r['name'][:110]}")
    print(f"\ntop {x.top} layers of {x.labels[0]} not in {x.labels[1]} (by name):")
    bn = {r["name"] for r in B}
    for r in sorted([r for r in A if r["name"] not in bn], key=lambda r: -r["averageMs"])[:x.top]:
        print(f"  {r['averageMs']:7.3f} ms  {r['name'][:110]}")


if __name__ == "__main__":
    main()
