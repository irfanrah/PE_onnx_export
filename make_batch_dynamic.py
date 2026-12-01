"""Make a modelopt INT8 PE graph truly batch-dynamic.

The INT8 pipeline exports the FP32 graph static at BT=12, modelopt calibrates at that shape and
writes every Reshape/Tile shape as a `Constant` NODE (not an initializer) with 12 baked in.
Production's `_make_axis0_dynamic` (vendored in Research-AI-mono src/int8/axis0.py) imports the
graph with onnx-graphsurgeon, which keeps Constant nodes as Variables, so its
`isinstance(shape_in, gs.Constant)` test fails for all 197 Reshapes and it rewrites nothing.
TensorRT then sees batch-12 constraints everywhere and collapses the 1/12/16 profile to 12/12/12
(engine sidecar: profile_bt_actual [12, 12, 12]). This script does the rewrite on the ONNX proto
directly:

  * Reshape with the batch at slot 0 and no other -1          -> slot 0 := -1
  * Reshape/Expand/Tile/ConstantOfShape with the batch at an inner slot, or a second -1
                                                              -> Concat(prefix, B, suffix)
  * Reshape slot equal to 12*K (head-merged batch) with no -1 -> slot := -1
  * folded constants with axis-0 == 12, uniform along it      -> (1, ...) + Expand(B, ...)

where B = Gather(Shape(input), 0). Value-info is dropped so TRT re-infers shapes.

    python make_batch_dynamic.py --in int8_clean.onnx --out int8_dyn.onnx [--baked 12]
"""
import argparse
import collections
import os

import numpy as np
import onnx
from onnx import helper, numpy_helper

SHAPE_ARG = {"Reshape": 1, "Expand": 1, "ConstantOfShape": 0, "Tile": 1}
COMPOUND_K = {8, 16, 577}   # batch merged with attn_pool heads, transformer heads, or tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baked", type=int, default=None, help="baked batch; default = input dim0 or 12")
    a = ap.parse_args()

    m = onnx.load(a.inp, load_external_data=True)
    g = m.graph
    d0 = g.input[0].type.tensor_type.shape.dim[0]
    baked = a.baked or (d0.dim_value if d0.HasField("dim_value") and d0.dim_value > 0 else 12)
    for io in list(g.input) + list(g.output):
        if io.type.tensor_type.shape.dim:
            io.type.tensor_type.shape.dim[0].ClearField("dim_value")
            io.type.tensor_type.shape.dim[0].dim_param = "batch"
    del g.value_info[:]

    init = {t.name: t for t in g.initializer}
    const_nodes = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
    consumers = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            consumers[i].append(n)

    def get_vals(name):
        if name in init:
            return numpy_helper.to_array(init[name])
        if name in const_nodes:
            return numpy_helper.to_array(const_nodes[name].attribute[0].t)
        return None

    def set_vals(name, vals):
        t = numpy_helper.from_array(vals, name)
        if name in init:
            init[name].CopyFrom(t)
        else:
            const_nodes[name].attribute[0].t.CopyFrom(t)

    new_nodes = []
    inp_name = g.input[0].name
    shape_out = "_bdyn/input_shape"
    bdim = "_bdyn/batch_dim"
    new_nodes.append(helper.make_node("Shape", [inp_name], [shape_out], name="_bdyn/Shape"))
    g.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "_bdyn/idx0"))
    new_nodes.append(helper.make_node("Gather", [shape_out, "_bdyn/idx0"], [bdim], name="_bdyn/Gather", axis=0))
    uid = [0]

    def batch_times(k):
        """int64[1] tensor = B * k."""
        if k == 1:
            return bdim
        uid[0] += 1
        kn = f"_bdyn/k{uid[0]}"
        g.initializer.append(numpy_helper.from_array(np.array([k], dtype=np.int64), kn))
        out = f"_bdyn/bk{uid[0]}"
        new_nodes.append(helper.make_node("Mul", [bdim, kn], [out], name=out))
        return out

    def splice(node, idx, vals, slots):
        """Replace node.input[idx] by Concat of constants and B*k at the given slots {pos: k}."""
        uid[0] += 1
        parts, run = [], []

        def flush():
            if run:
                nm = f"_bdyn/c{uid[0]}_{len(parts)}"
                g.initializer.append(numpy_helper.from_array(np.array(run, dtype=np.int64), nm))
                parts.append(nm); run.clear()
        for p, v in enumerate(vals.tolist()):
            if p in slots:
                flush(); parts.append(batch_times(slots[p]))
            else:
                run.append(v)
        flush()
        out = f"_bdyn/shape{uid[0]}"
        new_nodes.append(helper.make_node("Concat", parts, [out], name=out, axis=0))
        node.input[idx] = out

    stats = collections.Counter()
    for n in g.node:
        idx = SHAPE_ARG.get(n.op_type)
        if idx is None or len(n.input) <= idx:
            continue
        sname = n.input[idx]
        vals = get_vals(sname)
        if vals is None or vals.ndim != 1:
            stats["runtime_shape"] += 1
            continue
        v = vals.tolist()
        slots = {p: 1 for p, x in enumerate(v) if x == baked}
        has_neg1 = any(x == -1 for x in v)
        if not slots:
            # compound: one slot = baked*K (head-merged batch, K in {pool heads 8, heads 16, tokens
            # 577}), no -1 already -> -1 (Reshape only), else splice B*K. Any other multiple of the
            # batch is a coincidence: PE's RoPE grid reshape is [576, -1] with 576 = 24*24 patches
            # (= 12*48), and rewriting it to [B*48, -1] made TRT deduce B == 12 from the element
            # count and pin the whole engine to batch 12.
            comp = {p: x // baked for p, x in enumerate(v)
                    if x > baked and x % baked == 0 and x // baked in COMPOUND_K}
            if not comp:
                continue
            if n.op_type == "Reshape" and not has_neg1 and len(comp) == 1 \
                    and all(c.op_type == "Reshape" for c in consumers[sname]):
                nv = np.array(v, dtype=np.int64); nv[list(comp)[0]] = -1
                set_vals(sname, nv); stats["reshape_compound_-1"] += 1
            else:
                splice(n, idx, vals, comp); stats["splice_compound"] += 1
            continue
        if n.op_type == "Reshape" and list(slots) == [0] and not has_neg1 \
                and all(c.op_type == "Reshape" for c in consumers[sname]):
            nv = np.array(v, dtype=np.int64); nv[0] = -1
            set_vals(sname, nv); stats["reshape_slot0_-1"] += 1
        else:
            splice(n, idx, vals, slots); stats[f"splice_{n.op_type}"] += 1

    # Small int64 shape constants containing the baked batch that feed OTHER ops (the exporter's
    # `Where(Equal(c, -1), Shape(x), c)` idiom for view(B, -1, ...): c = [12, -1, -1] -> Equal/Where).
    # Rewrite the Constant node into Concat(prefix, B, suffix) producing the same tensor name.
    for name, cn in list(const_nodes.items()):
        t = cn.attribute[0].t
        if t.data_type not in (6, 7):
            continue
        vals = numpy_helper.to_array(t)
        if vals.ndim != 1 or vals.size > 16 or baked not in vals.tolist():
            continue
        users = consumers.get(name, [])
        if not users or all(u.op_type in SHAPE_ARG for u in users):
            continue  # already handled above (shape-arg consumers were spliced/edited)
        parts, run = [], []
        uid[0] += 1

        def flush2():
            if run:
                nm = f"_bdyn/w{uid[0]}_{len(parts)}"
                g.initializer.append(numpy_helper.from_array(np.array(run, dtype=np.int64), nm))
                parts.append(nm); run.clear()
        for v in vals.tolist():
            if v == baked:
                flush2(); parts.append(bdim)
            else:
                run.append(v)
        flush2()
        g.node.remove(cn)
        new_nodes.append(helper.make_node("Concat", parts, [name], name=f"_bdyn/where_shape{uid[0]}", axis=0))
        stats[f"splice_const->{'/'.join(sorted({u.op_type for u in users}))}"] += 1

    # folded-Expand constants: (baked, ...) uniform along axis 0
    for t in list(g.initializer):
        if t.name.startswith("_bdyn/") or len(t.dims) < 2 or t.dims[0] != baked:
            continue
        arr = numpy_helper.to_array(t)
        if not np.all(arr == arr[0:1]):
            continue
        users = consumers.get(t.name, [])
        if not users:
            continue
        un = t.name + "/_un"
        g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(arr[0:1]), un))
        uid[0] += 1
        rest = f"_bdyn/rest{uid[0]}"
        g.initializer.append(numpy_helper.from_array(np.array(arr.shape[1:], dtype=np.int64), rest))
        shp = f"_bdyn/eshape{uid[0]}"
        new_nodes.append(helper.make_node("Concat", [bdim, rest], [shp], name=shp, axis=0))
        out = t.name + "/_dyn"
        new_nodes.append(helper.make_node("Expand", [un, shp], [out], name=out))
        for u in users:
            for k, i in enumerate(u.input):
                if i == t.name:
                    u.input[k] = out
        stats["expand_folded_const"] += 1

    # prepend helper nodes (Shape/Gather/Concat/Mul) so they are topologically before users
    old = list(g.node)
    del g.node[:]
    g.node.extend(new_nodes + old)
    # toposort via onnx checker-free approach: Shape depends only on the input, all new nodes only
    # depend on _bdyn tensors or the input, so prepending is valid.
    print(f"baked batch {baked}: {dict(stats)}; +{len(new_nodes)} helper nodes")
    left = sum(1 for n in g.node for i in n.input[1:2] if n.op_type in SHAPE_ARG and (lambda v: v is not None and baked in v.tolist())(get_vals(i)))
    print("shape constants still containing the baked batch:", left)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    onnx.save(m, a.out, save_as_external_data=True, all_tensors_to_one_file=True,
              location=os.path.basename(a.out) + ".data", size_threshold=0)
    print("->", a.out)


if __name__ == "__main__":
    main()
