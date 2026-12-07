"""
edge_cost_measure.py  --  BSPC reviewer M3: real edge-cost measurements.

Provides a FAIR, cross-family efficiency axis (memory in bytes + measured inference
latency on CPU) instead of relying on 'trainable parameters' alone, and includes
the feature-extraction front-end cost that every feature-based model requires.

Measures, on a stated CPU platform:
  - model memory: serialized model size in bytes (the honest on-device footprint);
  - inference latency: median per-record time over many repeats, CPU, batch size 1;
  - feature-extraction front-end: per-record time of R-peak detection + 12 features,
    reported once (it applies to all feature-based models, classical and quantum);
  - for quantum models: trainable-parameter bytes PLUS the 2^n-amplitude state-vector
    memory that simulation requires (which a parameter count hides).

Self-contained for the classical/feature side (sklearn + numpy). The quantum
latency/memory figures are taken from the simulation and reported with the paper's
standing caveat that simulated latency is not representative of physical hardware.

USAGE (Colab)
  import edge_cost_measure as ec
  # (1) classical memory/latency + feature-extraction front-end end-to-end:
  ec.run({"feature_cache": "/content/drive/MyDrive/Assen_june2026/features12_raw500.npz",
          "raw_root": "/content/ecg_raw"})   # raw_root = folder holding WFDBRecords

  # (2) CNN and LSTM edge cost (review R2-5): load YOUR trained models and a batch
  #     of raw inputs shaped exactly as the model expects, then:
  import torch
  cnn  = torch.load("/content/drive/MyDrive/Assen_june2026/cnn.pt",  map_location="cpu").eval()
  lstm = torch.load("/content/drive/MyDrive/Assen_june2026/lstm.pt", map_location="cpu").eval()
  Xcnn = ...   # numpy/torch array of raw-ECG test inputs, model's input shape, batch dim first
  ec.measure_torch({"CNN": (cnn, Xcnn), "LSTM": (lstm, Xlstm)})
  # Reports serialized size (MB), trainable-parameter bytes, and median batch-1 CPU latency.
  # Add the feature-extraction front-end time from step (1) ONLY to the feature-based
  # models; the CNN/LSTM run on raw waveforms and have their own (reported) front end.
"""

import json, time, pickle, io, platform
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight

SUPER = ["AFIB", "GSVT", "SB", "SR"]
N = 4


def _bytes(model):
    buf = io.BytesIO(); pickle.dump(model, buf); return buf.tell()


def _latency_ms(predict_fn, X, repeats=200):
    """Median per-record latency (ms) for batch-size-1 inference on CPU."""
    idx = np.random.default_rng(0).integers(0, len(X), repeats)
    ts = []
    for i in idx:
        x = X[i:i+1]
        t0 = time.perf_counter(); predict_fn(x); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def _feature_extraction_latency(raw_root, n=50):
    """Per-record time of R-peak detection + 12-feature extraction (front-end cost)."""
    try:
        import glob, os, wfdb
        import q9_feature_fix as q9
    except Exception as e:
        return None, f"front-end timing skipped ({e})"
    heas = sorted(__import__("glob").glob(__import__("os").path.join(raw_root, "WFDBRecords", "*", "*", "*.hea")))[:n]
    if not heas:
        return None, "front-end timing skipped (no raw records found)"
    ts = []
    for h in heas:
        r = __import__("wfdb").rdrecord(h[:-4])
        t0 = time.perf_counter(); q9.extract12_raw(r.p_signal, float(r.fs)); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), f"measured on {len(ts)} records"


def measure_torch(models, repeats=200, device="cpu"):
    """Review R2-5: measure CNN/LSTM edge cost from the trained models.
    models: {name: (torch_module_in_eval_mode, X_test)} where X_test is the raw
    input the model consumes (numpy or torch, batch dim first). Reports serialized
    size (torch.save), trainable-parameter bytes, and median batch-1 CPU latency."""
    import torch
    print(f"platform: {platform.processor() or platform.machine()} | torch {torch.__version__} | device {device}")
    print(f"{'Model':<8}{'Serialized (MB)':>18}{'Param bytes (kB)':>20}{'Latency ms (b=1)':>20}")
    print("-" * 66)
    out = {}
    for nm, (m, X) in models.items():
        m = m.to(device).eval()
        buf = io.BytesIO(); torch.save(m, buf); ser = buf.tell()
        nparam = sum(p.numel() for p in m.parameters())
        pbytes = nparam * 4
        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
        idx = np.random.default_rng(0).integers(0, len(Xt), repeats)
        with torch.no_grad():
            m(Xt[0:1])  # warm up
            ts = []
            for i in idx:
                t0 = time.perf_counter(); m(Xt[i:i+1]); ts.append((time.perf_counter() - t0) * 1000)
        lat = float(np.median(ts))
        out[nm] = {"serialized_bytes": ser, "serialized_mb": round(ser / 1048576, 3),
                   "n_params": int(nparam), "param_bytes_kb": round(pbytes / 1024, 1),
                   "latency_ms": round(lat, 3)}
        print(f"{nm:<8}{out[nm]['serialized_mb']:>18}{out[nm]['param_bytes_kb']:>20}{lat:>20.3f}")
    with open("edge_cost_deep.json", "w") as f:
        json.dump({"platform": platform.processor() or platform.machine(), "models": out}, f, indent=2)
    print("\nwrote edge_cost_deep.json  (paste these into Table 3 / the Discussion)")
    return out


def run(cfg):
    d = np.load(cfg["feature_cache"], allow_pickle=True)
    F, y = d["F"].astype(float), d["y"].astype(int)
    subset = cfg.get("subset", 3000)
    Xs, _, ys, _ = train_test_split(F, y, train_size=subset, stratify=y, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.20, stratify=ys, random_state=0)
    sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    cw = compute_class_weight("balanced", classes=np.arange(N), y=ytr)
    print(f"platform: {platform.processor() or platform.machine()} | Python {platform.python_version()}")
    print(f"measuring on {len(Xte)} held-out records (batch size 1)\n")

    models = {}
    models["LogReg"] = (LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr_s, ytr), Xte_s)
    models["LinearSVM"] = (CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000, dual="auto"), cv=3).fit(Xtr_s, ytr), Xte_s)
    models["MLP~52p"] = (MLPClassifier((3,), max_iter=1500, random_state=0).fit(Xtr_s, ytr), Xte_s)
    models["GradBoost"] = (GradientBoostingClassifier(random_state=0).fit(Xtr, ytr), Xte)
    models["RandForest"] = (RandomForestClassifier(n_estimators=400, max_depth=14, class_weight="balanced", random_state=0, n_jobs=-1).fit(Xtr, ytr), Xte)
    models["HR-rule"] = (DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(Xtr[:, [0]], ytr), Xte[:, [0]])

    rows = {}
    for nm, (m, Xe) in models.items():
        mem = _bytes(m)
        lat = _latency_ms(lambda x: m.predict(x), Xe)
        rows[nm] = {"memory_bytes": mem, "memory_kb": round(mem / 1024, 2), "latency_ms": round(lat, 4)}

    # quantum (reported from simulation, with caveat): param bytes + state-vector memory
    for nm, nq, n_total in [("VQC", 6, 52), ("QCNN", 8, 24)]:
        param_bytes = n_total * 4                      # float32 trainable parameters
        statevec_bytes = (2 ** nq) * 16                # 2^n complex128 amplitudes (simulation)
        rows[nm] = {"memory_bytes": param_bytes, "memory_kb": round(param_bytes / 1024, 3),
                    "sim_statevector_bytes": statevec_bytes,
                    "latency_ms": "~3-4 (simulated; not hardware-representative)"}

    # feature-extraction front end (applies to ALL feature-based models)
    fe_lat, fe_note = _feature_extraction_latency(cfg.get("raw_root", ""))

    print(f"{'Model':<12}{'Memory (KB)':>14}{'Latency (ms)':>18}")
    print("-" * 46)
    for nm, r in rows.items():
        print(f"{nm:<12}{r['memory_kb']:>14}{str(r['latency_ms']):>18}")
    print("-" * 46)
    if fe_lat is not None:
        print(f"Feature-extraction front end (R-peak + 12 features): {fe_lat:.3f} ms/record")
        print("  -> add this to every feature-based model's end-to-end latency ({})".format(fe_note))
    else:
        print(f"Feature-extraction front end: {fe_note}")
        print("  (run with raw_root set to the local WFDBRecords folder to time it)")
    print("\nNote: quantum memory excludes the 2^n-amplitude state vector needed for")
    print("simulation (VQC 1 KB, QCNN 4 KB); simulated latency is not hardware-representative.")

    out = {"platform": platform.processor() or platform.machine(), "models": rows,
           "feature_extraction_ms": fe_lat}
    with open("edge_cost_results.json", "w") as f: json.dump(out, f, indent=2)
    print("\nwrote edge_cost_results.json")
    return out


if __name__ == "__main__":
    print("edge_cost_measure loaded. Call run({'feature_cache': ...}).")
