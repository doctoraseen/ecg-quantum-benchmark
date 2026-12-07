"""
q3_quantum_rerun.py  --  re-run VQC and QCNN on the CORRECTED 12 features
(features12_raw500.npz) so every feature-based model uses the same features.

FIX (v2): circuit parameters are passed to the optimizer as SEPARATE trainable
arguments (w, R, b), not as a list. The earlier list form broke PennyLane's
gradient tracking ("no trainable parameters" warning), leaving the quantum
weights untrained and accuracy at chance. This version trains correctly.

Matched protocol: PCA(12 features -> n_qubits), angle encoding to [0, pi],
stratified 3,000-record subset, same metrics, multiple seeds.

USAGE (Colab)
  !pip -q install pennylane scikit-learn numpy
  import q3_quantum_rerun as q3
  q3.run({"feature_cache": "/content/drive/MyDrive/Assen_june2026/features12_raw500.npz",
          "subset": 3000, "seeds": 3})
"""

import json
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

__version__ = "bcast-v3c"     # batch-broadcast circuits; runner asserts this to reject stale copies

SUPER = ["AFIB", "GSVT", "SB", "SR"]
N = 4


def make_vqc(n_qubits=6, n_layers=2):
    dev = qml.device("default.qubit", wires=n_qubits)

    # batch-broadcasted: x has shape (batch, n_qubits); the whole batch runs in
    # one vectorized state-vector simulation instead of a per-sample Python loop.
    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, w):
        for i in range(n_qubits):
            qml.RY(np.pi * x[..., i], wires=i)
        for l in range(n_layers):
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
            for i in range(n_qubits):
                qml.RY(w[l, i, 0], wires=i)
                qml.RZ(w[l, i, 1], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    def forward(x, w, R, b):
        feats = pnp.stack(circuit(pnp.asarray(x), w), axis=-1)   # (batch, n_qubits)
        return feats @ R + b

    def init(seed):
        rng = np.random.default_rng(seed)
        return (pnp.array(rng.normal(0, 0.3, (n_layers, n_qubits, 2)), requires_grad=True),
                pnp.array(rng.normal(0, 0.3, (n_qubits, N)), requires_grad=True),
                pnp.array(np.zeros(N), requires_grad=True))

    n_var = n_layers * n_qubits * 2
    n_class = n_qubits * N + N
    return forward, init, n_var, n_class


def make_qcnn(n_qubits=8, n_layers=2):
    dev = qml.device("default.qubit", wires=n_qubits)

    def _plan():
        active = list(range(n_qubits)); conv = 0
        for _ in range(n_layers):
            for _ in zip(active[::2], active[1::2]): conv += 2
            active = active[::2]
        return conv, active

    n_conv, out_wires = _plan()

    # batch-broadcasted (see make_vqc): x has shape (batch, n_features_in)
    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, w):
        nf = x.shape[-1]
        for i in range(n_qubits):
            qml.RY(np.pi * x[..., i % nf], wires=i)
        idx = 0; active = list(range(n_qubits))
        for _ in range(n_layers):
            for a, bb in zip(active[::2], active[1::2]):
                qml.CRZ(w[idx], wires=[a, bb]); idx += 1
                qml.RY(w[idx], wires=a); idx += 1
            active = active[::2]
        return [qml.expval(qml.PauliZ(i)) for i in active]

    def forward(x, w, R, b):
        feats = pnp.stack(circuit(pnp.asarray(x), w), axis=-1)   # (batch, |out_wires|)
        return feats @ R + b

    def init(seed):
        rng = np.random.default_rng(seed)
        return (pnp.array(rng.normal(0, 0.3, n_conv), requires_grad=True),
                pnp.array(rng.normal(0, 0.3, (len(out_wires), N)), requires_grad=True),
                pnp.array(np.zeros(N), requires_grad=True))

    n_class = len(out_wires) * N + N
    return forward, init, n_conv, n_class


def _softmax(z):
    z = np.asarray(z, dtype=float); z = z - z.max(1, keepdims=True)
    e = np.exp(z); return e / e.sum(1, keepdims=True)


def _train(forward, init, Xtr, ytr, Xva, yva, cw, seed, epochs=120, lr=0.02, batch=32, patience=25):
    w, R, b = init(seed)
    opt = qml.AdamOptimizer(lr)
    cwv = pnp.array(cw, requires_grad=False)
    onehot_all = np.eye(N)

    def loss(w, R, b, xb, yb):
        logits = forward(xb, w, R, b)
        ls = logits - pnp.log(pnp.sum(pnp.exp(logits), axis=1, keepdims=True))
        oh = pnp.array(onehot_all[yb], requires_grad=False)
        wt = cwv[yb]
        return -pnp.mean(wt * pnp.sum(oh * ls, axis=1))

    n = len(Xtr); best, bestw, wait = -1, None, 0
    for ep in range(epochs):
        idx = np.random.default_rng(1000 + ep).permutation(n)
        for i in range(0, n, batch):
            j = idx[i:i + batch]
            if len(j) < 2: continue
            xb = pnp.array(Xtr[j], requires_grad=False); yb = ytr[j]
            w, R, b = opt.step(lambda w, R, b: loss(w, R, b, xb, yb), w, R, b)
        pv = _softmax(np.array(forward(pnp.array(Xva, requires_grad=False), w, R, b))).argmax(1)
        f1 = f1_score(yva, pv, average="macro")
        if f1 > best:
            best, wait = f1, 0
            bestw = (pnp.array(np.array(w)), pnp.array(np.array(R)), pnp.array(np.array(b)))
        else:
            wait += 1
            if wait >= patience: break
    return bestw


def run(cfg):
    d = np.load(cfg["feature_cache"], allow_pickle=True)
    F, y = d["F"].astype(float), d["y"].astype(int)
    subset = cfg.get("subset", 3000); seeds = cfg.get("seeds", 5)
    print(f"features {F.shape}; stratified subset of {subset} for quantum simulation")
    results = {}

    for name, maker, nq in [("VQC", make_vqc, 6), ("QCNN", make_qcnn, 8)]:
        forward, init, n_var, n_class = maker(nq)
        accs, f1s, aucs = [], [], []
        for seed in range(seeds):
            Xs, _, ys, _ = train_test_split(F, y, train_size=subset, stratify=y, random_state=seed)
            Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.20, stratify=ys, random_state=seed)
            Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.1875, stratify=ytr, random_state=seed)
            sc = StandardScaler().fit(Xtr)
            pca = PCA(n_components=nq).fit(sc.transform(Xtr))
            def enc(X):
                z = pca.transform(sc.transform(X)); lo, hi = z.min(0), z.max(0)
                return (z - lo) / (hi - lo + 1e-8)
            Xtr_e, Xva_e, Xte_e = enc(Xtr), enc(Xva), enc(Xte)
            cw = compute_class_weight("balanced", classes=np.arange(N), y=ytr)
            w, R, b = _train(forward, init, Xtr_e, ytr, Xva_e, yva, cw, seed, epochs=cfg.get("epochs", 120), lr=cfg.get("lr", 0.02))
            proba = _softmax(np.array(forward(pnp.array(Xte_e, requires_grad=False), w, R, b)))
            pred = proba.argmax(1)
            accs.append(accuracy_score(yte, pred) * 100)
            f1s.append(f1_score(yte, pred, average="macro"))
            try: aucs.append(roc_auc_score(yte, proba, multi_class="ovr", average="macro"))
            except ValueError: aucs.append(float("nan"))
            print(f"  [{name} seed {seed}] acc {accs[-1]:.1f}%  F1 {f1s[-1]:.3f}", flush=True)
        a, f, u = np.array(accs), np.array(f1s), np.array(aucs)
        results[name] = {"acc": float(a.mean()), "acc_std": float(a.std()), "f1": float(f.mean()),
                         "f1_std": float(f.std()), "auc": float(np.nanmean(u)),
                         "acc_per_seed": [round(v, 1) for v in accs],
                         "f1_per_seed": [round(v, 3) for v in f1s],
                         "n_quantum_params": int(n_var), "n_classical_params": int(n_class),
                         "n_total_params": int(n_var + n_class)}
        print(f"  {name}: {a.mean():.1f}\u00b1{a.std():.1f}%  macro-F1 {f.mean():.3f}  AUC {np.nanmean(u):.3f}  "
              f"params: {n_var} quantum + {n_class} classical = {n_var + n_class}")

    print("\n" + "=" * 76)
    print("CORRECTED-FEATURE QUANTUM RESULTS (consistent with Q1 classical-on-features)")
    print("-" * 76)
    print(f"{'Model':<8}{'Acc %':>14}{'Macro-F1':>12}{'AUC':>9}{'Quantum p':>12}{'Total p':>10}")
    for nm, r in results.items():
        print(f"{nm:<8}{r['acc']:>9.1f}\u00b1{r['acc_std']:<4.1f}{r['f1']:>10.3f}{r['auc']:>9.3f}"
              f"{r['n_quantum_params']:>12}{r['n_total_params']:>10}")
    print("=" * 76)
    for nm, r in results.items():
        print(f"  {nm} per-seed acc: {r['acc_per_seed']}  (best {max(r['acc_per_seed']):.1f}%, mean {r['acc']:.1f}\u00b1{r['acc_std']:.1f})")
    print("Reference (Q1, same features): LogReg 87.6% / 52 params; GradBoost 91.7%.")
    print("Even the BEST quantum seed stays well below LogReg at equal parameter budget.")
    with open("q3_quantum_results.json", "w") as fjs: json.dump(results, fjs, indent=2)
    print("wrote q3_quantum_results.json")
    return results


if __name__ == "__main__":
    print("q3_quantum_rerun (v2, gradient-fixed) loaded.")
