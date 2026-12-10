"""K service processes sharing the GPU (default time-slicing, no MPS), each bt channels, random tick phase."""
import json, os, subprocess, sys, time
import numpy as np
eng, bt, ks, outdir, tag = sys.argv[1], int(sys.argv[2]), [int(k) for k in sys.argv[3].split(",")], sys.argv[4], sys.argv[5]
PY = "/home/work/venvs/ftpe/bin/python"; here = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(0); rows = []
for K in ks:
    t_start = time.time() + 25 + 2.0 * K; ticks = 40; procs = []
    for i in range(K):
        o = f"{outdir}/mp_{tag}_K{K}_{i}.json"
        procs.append((o, subprocess.Popen([PY, here + "/mp_worker.py", eng, str(bt), str(t_start), str(float(rng.uniform(0, 0.5))), str(ticks), o],
                                          env=dict(os.environ, PYTHONWARNINGS="ignore"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
    for _, p in procs: p.wait()
    lat = []; late = 0; fail = 0
    for o, p in procs:
        if p.returncode != 0 or not os.path.exists(o): fail += 1; continue
        d = json.load(open(o)); lat += d["lat"][5:]; late += d["late"]; os.remove(o)
    t = np.array(lat) if lat else np.array([float("nan")])
    r = dict(K=K, bt=bt, channels=K * bt, mean_ms=float(t.mean()), median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)), max_ms=float(t.max()), late=late, failed=fail)
    rows.append(r); print(f"{tag} K={K:3d} x bt {bt} = {K*bt:4d} ch  mean {r['mean_ms']:7.1f} median {r['median_ms']:7.1f} p95 {r['p95_ms']:7.1f} max {r['max_ms']:7.1f} ms  late {late} failed {fail}", flush=True)
    json.dump(dict(tag=tag, engine=eng, bt=bt, rows=rows), open(f"{outdir}/mp_{tag}.json", "w"), indent=1)
