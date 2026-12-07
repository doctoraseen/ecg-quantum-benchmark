"""
edge_cost_measure.py  --  v2, standardized edge-cost measurement (BSPC R1-M3 / Q7).

Gives a FAIR, cross-family efficiency axis to sit beside accuracy: model memory
(serialized bytes, one definition for every model) and inference latency measured
under a stated, repeatable protocol on a stated CPU, with the shared feature-
extraction front end timed once and added to the feature-based models for an
honest end-to-end figure.

WHAT IS NEW vs v1
  * a run manifest: UTC time, platform, CPU, thread count, and library versions,
    saved with the results (project reproducibility rule);
  * a defined latency protocol: fixed warm-up then a fixed number of timed
    single-record predictions, reporting median and 90th percentile (ms);
  * the entries missing from v1 are added: MLP(38 p), the quantum-kernel SVM,
    and the raw-waveform CNN and LSTM (when PyTorch and the trained models are
    available);
  * end-to-end latency = feature front end + model, reported for feature-based
    models.

All models are fitted on the SAME fixed matched-subset split as the accuracy run
(revision_fair_rerun), so the memory/latency figures correspond to the models in
Table 3.

RUNTIME:  CPU, High-RAM OFF. Latency is single-process, batch size 1; set the
runtime to CPU so the numbers describe an edge-like CPU, not a server GPU.

USAGE (Colab)
  import edge_cost_measure as ec
  ec.run({"feature_cache": "/content/drive/MyDrive/Assen_june2026/features12_raw500.npz",
          "raw_root": "/content/ecg_raw",          # optional: for front-end timing
          "cnn_path": "/content/drive/MyDrive/Assen_june2026/cnn.pt",   # optional
          "lstm_path": "/content/drive/MyDrive/Assen_june2026/lstm.pt", # optional
          "out_dir": "/content/drive/MyDrive/Assen_june2026/results"})
"""

import json, time, pickle, io, platform, os, datetime
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight

SUPER = ["AFIB", "GSVT", "SB", "SR"]
N = 4
WARMUP = 20            # untimed warm-up predictions
REPEATS = 500          # timed single-record predictions


# ---------------------------------------------------------------- manifest
def _manifest():
    import sklearn, scipy
    man = {"utc": datetime.datetime.utcnow().isoformat() + "Z",
           "platform": platform.platform(),
           "processor": platform.processor() or platform.machine(),
           "cpu_count": os.cpu_count(),
           "python": platform.python_version(),
           "numpy": np.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__}
    for opt in ("pennylane", "torch"):
        try:
            man[opt] = __import__(opt).__version__
        except Exception:
            man[opt] = None
    try:    # physical CPU model on Linux
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.startswith("model name"):
                    man["cpu_model"] = ln.split(":", 1)[1].strip(); break
    except Exception:
        pass
    return man


# ---------------------------------------------------------------- helpers
def _bytes(model):
    buf = io.BytesIO(); pickle.dump(model, buf); return buf.tell()


def _latency_ms(predict_fn, X):
    """Median and p90 per-record latency (ms), batch size 1, after a warm-up."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(X), WARMUP + REPEATS)
    for i in idx[:WARMUP]:
        predict_fn(X[i:i+1])
    ts = []
    for i in idx[WARMUP:]:
        t0 = time.perf_counter(); predict_fn(X[i:i+1]); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def _front_end_ms(raw_root, n=50):
    """Per-record R-peak detection + 12-feature extraction time (ms)."""
    try:
        import glob, wfdb, q9_feature_fix as q9
    except Exception as e:
        return None, f"front-end timing skipped ({e})"
    heas = sorted(glob.glob(os.path.join(raw_root, "WFDBRecords", "*", "*", "*.hea")))[:n]
    if not heas:
        return None, "front-end timing skipped (no raw records found at raw_root)"
    ts = []
    for h in heas:
        r = wfdb.rdrecord(h[:-4])
        t0 = time.perf_counter(); q9.extract12_raw(r.p_signal, float(r.fs))
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), f"median over {len(ts)} records"


def _enc(pca, sc, X):
    z = pca.transform(sc.transform(X)); lo, hi = z.min(0), z.max(0)
    return (z - lo) / (hi - lo + 1e-8)


# ---------------------------------------------------------------- CNN / LSTM (optional)
def _torch_models(cfg):
    """Measure the raw-waveform CNN and LSTM if PyTorch is available. Loads the
    user's trained models when paths are given; otherwise builds architectures that
    match the reported parameter counts (size and latency depend on architecture,
    not on the trained weights) and flags the numbers for confirmation."""
    try:
        import torch, torch.nn as nn
    except Exception as e:
        return {}, f"CNN/LSTM skipped (PyTorch not available: {e})"
    torch.set_num_threads(1)
    L = cfg.get("raw_len", 5000)        # 10 s at 500 Hz
    leads = cfg.get("leads", 12)
    out = {}

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv1d(leads, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
                nn.Conv1d(16, 16, 5, padding=2), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
                nn.Conv1d(16, 12, 3, padding=1), nn.BatchNorm1d(12), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
            self.h = nn.Linear(12, N)
        def forward(self, x): return self.h(self.f(x).squeeze(-1))

    class LSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.r = nn.LSTM(leads, 64, num_layers=2, batch_first=True, bidirectional=True)
            self.h = nn.Linear(128, N)
        def forward(self, x):
            o, _ = self.r(x); return self.h(o[:, -1, :])

    import torch as T
    for name, Net, path, shape in [
            ("CNN", CNN, cfg.get("cnn_path"), (1, leads, L)),
            ("LSTM", LSTM, cfg.get("lstm_path"), (1, L, leads))]:
        m = Net().eval()
        loaded = False
        if path and os.path.exists(path):
            try:
                sd = T.load(path, map_location="cpu")
                m.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd)
                loaded = True
            except Exception as ex:
                print(f"  ({name}: could not load {path}: {ex}; using architecture only)")
        nparam = sum(p.numel() for p in m.parameters())
        buf = io.BytesIO(); T.save(m.state_dict(), buf); mem = buf.tell()
        x = T.randn(*shape)
        with T.no_grad():
            for _ in range(WARMUP): m(x)
            ts = []
            for _ in range(REPEATS):
                t0 = time.perf_counter(); m(x); ts.append((time.perf_counter() - t0) * 1000)
        out[name] = {"params": int(nparam), "memory_kb": round(mem / 1024, 1),
                     "latency_ms": round(float(np.median(ts)), 3),
                     "latency_p90_ms": round(float(np.percentile(ts, 90)), 3),
                     "weights_loaded": loaded,
                     "note": "" if loaded else "architecture-only; CONFIRM against the trained model"}
    return out, "ok"


# ---------------------------------------------------------------- main
def run(cfg):
    out_dir = cfg.get("out_dir", "."); os.makedirs(out_dir, exist_ok=True)
    man = _manifest()
    print("platform:", man.get("cpu_model", man["processor"]), "| cores", man["cpu_count"],
          "| Python", man["python"])
    print(f"latency protocol: batch 1, {WARMUP} warm-up + {REPEATS} timed predictions, median & p90\n")

    d = np.load(cfg["feature_cache"], allow_pickle=True)
    F, y = d["F"].astype(float), d["y"].astype(int)
    subset = cfg.get("subset", 3000)
    # SAME fixed split as the accuracy run
    idx = np.arange(len(F))
    ip, _, yp, _ = train_test_split(idx, y, train_size=subset, stratify=y, random_state=0)
    idv, ite, ydv, yte = train_test_split(ip, yp, test_size=0.20, stratify=yp, random_state=0)
    itr, iva, ytr, yva = train_test_split(idv, ydv, test_size=0.1875, stratify=ydv, random_state=0)
    Xtr, Xte = F[itr], F[ite]
    sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    cw = compute_class_weight("balanced", classes=np.arange(N), y=ytr)

    rows = {}
    def add(name, model, Xe):
        mem = _bytes(model); lat, p90 = _latency_ms(lambda x: model.predict(x), Xe)
        rows[name] = {"memory_bytes": mem, "memory_kb": round(mem / 1024, 2),
                      "latency_ms": round(lat, 4), "latency_p90_ms": round(p90, 4)}

    add("LogReg", LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr_s, ytr), Xte_s)
    add("LinearSVM", CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000, dual="auto"), cv=3).fit(Xtr_s, ytr), Xte_s)
    add("MLP~55p", MLPClassifier((3,), max_iter=800, random_state=0, early_stopping=True).fit(Xtr_s, ytr), Xte_s)
    add("MLP~38p", MLPClassifier((2,), max_iter=800, random_state=0, early_stopping=True).fit(Xtr_s, ytr), Xte_s)
    add("GradBoost", GradientBoostingClassifier(random_state=0).fit(Xtr, ytr), Xte)
    add("RandForest", RandomForestClassifier(n_estimators=400, max_depth=14, class_weight="balanced", random_state=0, n_jobs=-1).fit(Xtr, ytr), Xte)
    add("HR-rule", DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(Xtr[:, [0]], ytr), Xte[:, [0]])

    # quantum-kernel SVM: measure encode + kernel-row + SVC predict against support vectors
    try:
        import pennylane as qml
        nq = 6; dev = qml.device("default.qubit", wires=nq)
        @qml.qnode(dev)
        def state(x):
            qml.AngleEmbedding(x, wires=range(nq)); return qml.state()
        pca6 = PCA(n_components=6).fit(Xtr_s)
        Etr, Ete = _enc(pca6, sc, Xtr), _enc(pca6, sc, Xte)
        rng = np.random.default_rng(0); cap = cfg.get("qsvm_cap", 700)
        sel = rng.choice(len(Etr), min(cap, len(Etr)), replace=False)
        Str = np.stack([np.asarray(state(x)) for x in Etr[sel]])
        Ktr = np.abs(Str.conj() @ Str.T) ** 2
        svc = SVC(kernel="precomputed", class_weight="balanced").fit(Ktr, ytr[sel])
        def qpredict(x1):
            s = np.asarray(state(_enc(pca6, sc, x1)[0]))
            k = (np.abs(Str.conj() @ s) ** 2).reshape(1, -1)
            return svc.predict(k)
        lat, p90 = _latency_ms(qpredict, Xte)
        mem = _bytes(svc) + Str.nbytes      # SVC plus the support-vector state table it needs
        rows["QSVM"] = {"memory_bytes": int(mem), "memory_kb": round(mem / 1024, 2),
                        "latency_ms": round(lat, 4), "latency_p90_ms": round(p90, 4),
                        "note": "simulated (state-vector); includes support-vector state table; not hardware-representative"}
    except Exception as e:
        rows["QSVM"] = {"note": f"skipped ({e})"}

    # VQC / QCNN: forward-pass latency (simulated) + parameter and state-vector memory
    try:
        import q3_quantum_rerun as q3
        from pennylane import numpy as pnp
        for name, maker, nq, ntot in [("VQC", q3.make_vqc, 6, 52), ("QCNN", q3.make_qcnn, 8, 24)]:
            pcaq = PCA(n_components=nq).fit(Xtr_s)
            fwd, init, _, _ = maker(nq, 2); w, R, b = init(0)
            def f(x1, fwd=fwd, pcaq=pcaq, w=w, R=R, b=b):
                return np.array(fwd(pnp.array(_enc(pcaq, sc, x1), requires_grad=False), w, R, b))
            lat, p90 = _latency_ms(f, Xte)
            param_bytes = ntot * 4; statevec_bytes = (2 ** nq) * 16
            rows[name] = {"memory_bytes": param_bytes, "memory_kb": round(param_bytes / 1024, 3),
                          "sim_statevector_kb": round(statevec_bytes / 1024, 3),
                          "latency_ms": round(lat, 4), "latency_p90_ms": round(p90, 4),
                          "note": "simulated forward pass; not representative of quantum hardware"}
    except Exception as e:
        rows["VQC"] = rows.get("VQC", {"note": f"skipped ({e})"})

    # raw-waveform CNN / LSTM (optional)
    tmods, tnote = _torch_models(cfg)
    rows.update(tmods)

    # feature-extraction front end + end-to-end for feature-based models
    fe_ms, fe_note = _front_end_ms(cfg.get("raw_root", ""))
    feature_based = {"LogReg", "LinearSVM", "MLP~55p", "MLP~38p", "GradBoost", "RandForest", "HR-rule", "QSVM", "VQC", "QCNN"}
    if fe_ms is not None:
        for nm in feature_based:
            if "latency_ms" in rows.get(nm, {}):
                rows[nm]["end_to_end_ms"] = round(rows[nm]["latency_ms"] + fe_ms, 4)

    # print
    print(f"{'Model':<12}{'Memory':>12}{'Lat ms':>10}{'p90 ms':>10}{'end2end ms':>12}")
    print("-" * 56)
    for nm, r in rows.items():
        mem = f"{r['memory_kb']:.2f} kB" if "memory_kb" in r else "—"
        lat = f"{r['latency_ms']:.3f}" if "latency_ms" in r else "—"
        p90 = f"{r.get('latency_p90_ms', float('nan')):.3f}" if "latency_ms" in r else "—"
        e2e = f"{r['end_to_end_ms']:.3f}" if "end_to_end_ms" in r else "—"
        print(f"{nm:<12}{mem:>12}{lat:>10}{p90:>10}{e2e:>12}")
    print("-" * 56)
    if fe_ms is not None:
        print(f"feature-extraction front end: {fe_ms:.3f} ms/record ({fe_note})")
    else:
        print(f"feature-extraction front end: {fe_note}")
    print("note:", tnote)

    result = {"manifest": man, "models": rows, "feature_extraction_ms": fe_ms,
              "protocol": {"batch_size": 1, "warmup": WARMUP, "repeats": REPEATS,
                           "latency": "median & p90 per-record, single process"}}
    with open(os.path.join(out_dir, "edge_cost_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\nwrote edge_cost_results.json ->", out_dir)
    return result


if __name__ == "__main__":
    print("edge_cost_measure v2 loaded. Call run({'feature_cache': ...}).")
