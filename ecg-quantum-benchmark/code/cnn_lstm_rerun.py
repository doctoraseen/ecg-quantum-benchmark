"""
cnn_lstm_rerun.py  --  raw-waveform CNN and BiLSTM reference models, re-run with
saved checkpoints, fixed logged split, multiple seeds, 95% CIs, and edge cost.
Closes R2 points 3 (seeds / test-set definition / CIs), 5 (CNN/LSTM memory and
latency), and 7 (how the deep nets were tuned).
__version__ = "cnnlstm-v1"

WHY A SELF-CHECK FIRST
----------------------
The deep nets must carry the SAME four-class labels as the feature-based models.
build_cache() re-derives the labels from the database's own ConditionNames file
(authoritative, not guessed) and PRINTS the class counts. They must read
AFIB 9,772 ; GSVT 8,156 ; SB 16,539 ; SR 9,737 (44,204 total). If they match,
the labelling is consistent with the rest of the paper; if not, stop and send me
the printout before training.

COLAB RUNTIME:  GPU T4 (16 GB), High-RAM only if target_len > 1500. Reason: CNN
and BiLSTM training is the one GPU-bound step in this project; mixed precision
(FP16) is used on T4. Debug on CPU with subset=2000 first; full run on GPU.
Expect ~1-2 h for 2 models x 3 seeds at target_len=1000. Checkpoints are written
to Drive after every seed so a disconnect loses at most one seed.

USAGE (Colab)
  !pip -q install wfdb torch scikit-learn scipy numpy
  import cnn_lstm_rerun as cl
  # 1) build the raw cache ONCE and CHECK the class counts it prints.
  #    condition_csv is optional: if omitted, embedded rhythm codes are used and
  #    the class-count self-check validates them.
  cl.build_cache(raw_root="/content/ecg_raw",
                 out_npz="/content/drive/MyDrive/Assen_june2026/raw12_len1000.npz",
                 condition_csv="/content/ecg_raw/ConditionNames_SNOMED-CT.csv",  # or omit
                 target_len=1000)
  # 2) train + evaluate + save checkpoints + measure edge cost:
  cl.run(cache="/content/drive/MyDrive/Assen_june2026/raw12_len1000.npz",
         out_dir="/content/drive/MyDrive/Assen_june2026/dl_results",
         seeds=3)
"""

__version__ = "cnnlstm-v1"

import os, json, glob, time, io, platform
import numpy as np

SUPER = ["AFIB", "GSVT", "SB", "SR"]
N = 4
EXPECTED = {"AFIB": 9772, "GSVT": 8156, "SB": 16539, "SR": 9737}
# four-class grouping BY RHYTHM ACRONYM (names are unambiguous; codes come from the CSV)
GROUP = {"AFIB": "AFIB", "AF": "AFIB", "AFL": "AFIB",
         "SB": "SB",
         "SR": "SR", "SI": "SR", "SA": "SR",
         "ST": "GSVT", "SVT": "GSVT", "AT": "GSVT", "AVNRT": "GSVT",
         "AVRT": "GSVT", "SAAWR": "GSVT"}

# Fallback SNOMED-CT code -> acronym for the 11 Chapman-Shaoxing rhythms, used
# only when the ConditionNames CSV is not supplied. The class-count self-check
# in build_cache() validates these against the published counts.
RHYTHM_CODES = {"426177001": "SB", "426783006": "SR", "164889003": "AFIB",
                "427084000": "ST", "164890007": "AF", "427393009": "SI",
                "426761007": "SVT", "713422000": "AT", "233896004": "AVNRT",
                "233897008": "AVRT", "195080001": "SAAWR"}


# ===========================================================================
# Data: build a raw-waveform cache with authoritative labels + self-check
# ===========================================================================
def _load_condition_map(condition_csv):
    """Map SNOMED code -> acronym from the database's ConditionNames file, or fall
    back to the embedded rhythm codes when the CSV is missing/None."""
    if not condition_csv or not os.path.exists(condition_csv):
        print("ConditionNames CSV not found; using embedded rhythm codes "
              "(the class-count self-check will validate them).")
        return dict(RHYTHM_CODES)
    import csv
    code2acr = {}
    with open(condition_csv, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            acr = row[0].strip()
            code = row[-1].strip()
            if code.isdigit():
                code2acr[code] = acr.upper()
    return code2acr


def _dx_codes(record):
    for c in getattr(record, "comments", []) or []:
        if c.strip().lower().startswith("dx"):
            return [x.strip() for x in c.split(":", 1)[1].split(",")]
    return []


def build_cache(raw_root, out_npz, condition_csv=None, target_len=1000, max_records=None):
    import wfdb
    from scipy.signal import resample
    code2acr = _load_condition_map(condition_csv)
    heas = sorted(glob.glob(os.path.join(raw_root, "WFDBRecords", "*", "*", "*.hea")))
    if max_records:
        heas = heas[:max_records]
    print(f"scanning {len(heas)} records; target length {target_len}")
    X, y, ids, counts = [], [], [], {s: 0 for s in SUPER}
    skipped = 0
    for h in heas:
        rec_path = h[:-4]
        try:
            r = wfdb.rdrecord(rec_path)
        except Exception:
            skipped += 1; continue
        grp = None
        for code in _dx_codes(r):
            acr = code2acr.get(code)
            if acr in GROUP:
                grp = GROUP[acr]; break
        if grp is None:
            skipped += 1; continue
        sig = np.asarray(r.p_signal, dtype=np.float32)      # (L, 12)
        if sig.shape[1] < 12 or not np.isfinite(sig).all():
            sig = np.nan_to_num(sig)
        sig = resample(sig, target_len, axis=0)             # (target_len, 12)
        mu = sig.mean(0, keepdims=True); sd = sig.std(0, keepdims=True) + 1e-8
        sig = (sig - mu) / sd
        X.append(sig.T.astype(np.float32))                  # (12, target_len)
        y.append(SUPER.index(grp)); ids.append(os.path.basename(rec_path))
        counts[grp] += 1
    X = np.stack(X); y = np.asarray(y, np.int64)
    print(f"kept {len(y)} records, skipped {skipped}")
    print("class counts:", counts)
    ok = all(counts[s] == EXPECTED[s] for s in SUPER)
    print("LABEL SELF-CHECK vs published counts:",
          "PASS - labelling matches the feature models" if ok else
          f"MISMATCH - expected {EXPECTED}; verify before training")
    np.savez_compressed(out_npz, X=X, y=y, ids=np.array(ids), target_len=target_len)
    print("wrote", out_npz, "| X", X.shape)
    return out_npz


# ===========================================================================
# Models (module-level so whole-model checkpoints are picklable/portable;
# param counts printed at runtime -- update Table 3 to the actual values)
# ===========================================================================
import torch.nn as _nn


class CNN1D(_nn.Module):
    def __init__(self, c_in=12):
        super().__init__()
        self.f = _nn.Sequential(
            _nn.Conv1d(c_in, 32, 7, padding=3), _nn.BatchNorm1d(32), _nn.ReLU(), _nn.MaxPool1d(4),
            _nn.Conv1d(32, 48, 5, padding=2), _nn.BatchNorm1d(48), _nn.ReLU(), _nn.MaxPool1d(4),
            _nn.Conv1d(48, 64, 3, padding=1), _nn.BatchNorm1d(64), _nn.ReLU(), _nn.AdaptiveAvgPool1d(1))
        self.head = _nn.Sequential(_nn.Flatten(), _nn.Linear(64, 128), _nn.ReLU(), _nn.Linear(128, N))

    def forward(self, x):                      # x: (B, 12, L)
        return self.head(self.f(x))


class BiLSTM(_nn.Module):
    def __init__(self, c_in=12, hidden=64):
        super().__init__()
        self.lstm = _nn.LSTM(c_in, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.head = _nn.Linear(hidden * 2, N)

    def forward(self, x):                      # x: (B, 12, L) -> (B, L, 12)
        o, _ = self.lstm(x.transpose(1, 2))
        return self.head(o[:, -1, :])


def _models():
    return {"CNN": CNN1D, "LSTM": BiLSTM}


def _nparams(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ===========================================================================
# Train / evaluate / CI / edge
# ===========================================================================
def _bootstrap_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = len(y)
    # paired bootstrap: resample record indices once per draw
    accs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m); accs[i] = np.mean(y[idx] == p[idx]) * 100
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def _predict(m, X, device, bs=256):
    """Batched inference to keep activation memory bounded (the LSTM over a full
    5k-sample batch at seq-length 1000 would otherwise need ~18 GB)."""
    import torch
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor(X[i:i + bs], device=device)
            out.append(m(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


def _train_one(Model, Xtr, ytr, Xva, yva, Xte, yte, seed, device, epochs=40, lr=1e-3, patience=8):
    import torch, torch.nn as nn
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.utils.class_weight import compute_class_weight
    torch.manual_seed(seed); np.random.seed(seed)
    m = Model().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    cw = compute_class_weight("balanced", classes=np.arange(N), y=ytr)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    Xtr_t = torch.tensor(Xtr, device=device); ytr_t = torch.tensor(ytr, device=device)
    bs = 128; nbatch = int(np.ceil(len(Xtr) / bs)); best, best_state, wait = -1, None, 0
    for ep in range(epochs):
        m.train(); order = torch.randperm(len(Xtr))
        for b in range(nbatch):
            j = order[b * bs:(b + 1) * bs]
            opt.zero_grad()
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                enabled=(device == "cuda")):
                loss = lossf(m(Xtr_t[j]), ytr_t[j])
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        pv = _predict(m, Xva, device)
        f1 = f1_score(yva, pv, average="macro")
        if f1 > best:
            best, wait = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    m.load_state_dict(best_state)
    pte = _predict(m, Xte, device)
    return m, accuracy_score(yte, pte) * 100, f1_score(yte, pte, average="macro"), pte


def _edge(m, Xte, device="cpu", repeats=200):
    import torch
    m = m.to("cpu").eval()
    buf = io.BytesIO(); torch.save(m, buf); ser = buf.tell()
    Xt = torch.tensor(Xte[:repeats + 20])
    with torch.no_grad():
        m(Xt[0:1])
        ts = []
        for i in range(repeats):
            t0 = time.perf_counter(); m(Xt[i:i + 1]); ts.append((time.perf_counter() - t0) * 1000)
    return ser, float(np.median(ts)), float(np.percentile(ts, 90))


def run(cache, out_dir, seeds=3, test_size=0.2, val_size=0.15, epochs=40):
    import torch
    from sklearn.model_selection import train_test_split
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(cache, allow_pickle=True)
    X, y, ids = d["X"].astype(np.float32), d["y"].astype(np.int64), d["ids"]
    print(f"{__version__} | device {device} | X {X.shape} | classes {np.bincount(y).tolist()}")

    # fixed, logged, stratified split (one recording per subject => patient-level)
    idx = np.arange(len(y))
    tr_i, te_i = train_test_split(idx, test_size=test_size, stratify=y, random_state=0)
    tr_i, va_i = train_test_split(tr_i, test_size=val_size, stratify=y[tr_i], random_state=0)
    with open(os.path.join(out_dir, "dl_split_ids.json"), "w") as f:
        json.dump({"train": ids[tr_i].tolist(), "val": ids[va_i].tolist(),
                   "test": ids[te_i].tolist()}, f)
    Xtr, Xva, Xte = X[tr_i], X[va_i], X[te_i]
    ytr, yva, yte = y[tr_i], y[va_i], y[te_i]
    print(f"split: train {len(ytr)}, val {len(yva)}, test {len(yte)} (fixed, logged)")

    from sklearn.metrics import accuracy_score, f1_score
    results = {}
    for name, Model in _models().items():
        nparam = _nparams(Model())
        accs, f1s, pte0 = [], [], None
        for s in range(seeds):
            ckpt = os.path.join(out_dir, f"{name.lower()}_seed{s}.pt")
            if os.path.exists(ckpt):     # reuse an already-trained seed (resume after a crash)
                m = Model().to(device); m.load_state_dict(torch.load(ckpt, map_location=device))
                pte = _predict(m, Xte, device)
                acc = accuracy_score(yte, pte) * 100; f1 = f1_score(yte, pte, average="macro")
                print(f"  {name} seed {s}: reused checkpoint, acc {acc:.2f}%  macroF1 {f1:.3f}", flush=True)
            else:
                m, acc, f1, pte = _train_one(Model, Xtr, ytr, Xva, yva, Xte, yte, s, device, epochs=epochs)
                torch.save(m.state_dict(), ckpt)
                print(f"  {name} seed {s}: acc {acc:.2f}%  macroF1 {f1:.3f}", flush=True)
            accs.append(acc); f1s.append(f1)
            if s == 0:
                pte0 = pte
        ci = _bootstrap_ci(yte, pte0)
        ser, lat, lat90 = _edge(m, Xte)
        a = np.array(accs)
        results[name] = {"params": int(nparam), "acc": float(a.mean()), "acc_std": float(a.std(ddof=1) if seeds > 1 else 0.0),
                         "acc_per_seed": [round(v, 2) for v in accs],
                         "macro_f1": float(np.mean(f1s)), "ci95_test": [round(ci[0], 2), round(ci[1], 2)],
                         "serialized_bytes": ser, "serialized_kb": round(ser / 1024, 1),
                         "latency_ms": round(lat, 3), "latency_p90_ms": round(lat90, 3)}
        print(f"  => {name}: {a.mean():.2f} +/- {results[name]['acc_std']:.2f}%  params {nparam}  "
              f"serialized {results[name]['serialized_kb']} kB  latency {lat:.3f} ms  CI {ci}")
        with open(os.path.join(out_dir, "dl_results.json"), "w") as f:   # incremental save
            json.dump({"models": results}, f, indent=2)

    manifest = {"version": __version__, "utc": __import__("datetime").datetime.utcnow().isoformat() + "Z",
                "platform": platform.platform(), "device": device, "torch": torch.__version__,
                "numpy": np.__version__, "python": platform.python_version(),
                "seeds": seeds, "test_size": test_size, "val_size": val_size,
                "target_len": int(d["target_len"]), "split": "fixed stratified, logged in dl_split_ids.json"}
    out = {"models": results, "manifest": manifest}
    with open(os.path.join(out_dir, "dl_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\n" + "=" * 70)
    for nm, r in results.items():
        print(f"{nm:<6} acc {r['acc']:.2f}±{r['acc_std']:.2f}%  F1 {r['macro_f1']:.3f}  "
              f"params {r['params']}  {r['serialized_kb']} kB  {r['latency_ms']} ms  CI {r['ci95_test']}")
    print("wrote dl_results.json, dl_split_ids.json, and per-seed checkpoints ->", out_dir)
    return out


if __name__ == "__main__":
    print(f"cnn_lstm_rerun {__version__} loaded. build_cache(...) then run(...).")
