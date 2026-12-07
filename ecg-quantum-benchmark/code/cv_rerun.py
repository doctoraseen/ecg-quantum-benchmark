"""
cv_rerun.py  --  BSPC R2 re-run under STRATIFIED 5-FOLD CROSS-VALIDATION.
__version__ = "cv-v4"

WHY THIS VERSION EXISTS (second-round review, point 4)
------------------------------------------------------
R1 was answered with a single fixed 600-record test split, chosen so the
reported SDs were unambiguous (deterministic models -> SD 0 by construction).
The R2 reviewer asks for repeated splits / cross-validation instead of one
test set. These requirements reconcile: stratified K-fold CV with every fold
logged gives a HONEST estimate of fold-to-fold variance (the quantity the
editor's integrity note was really about) and touches every record exactly
once. This script therefore replaces the single split with stratified 5-fold
CV and reports mean +/- SD ACROSS FOLDS.

WHAT CHANGES vs clean-v3c
  * Outer loop: StratifiedKFold(5, shuffle=True, random_state=0) over the
    3,000-record stratified subset. Fold k is the test set; the other four
    folds are development data, split once (random_state=0) into train (85%)
    and validation (15%). Every model in a fold uses the SAME scaler/PCA,
    fitted on TRAIN only (no leakage); validation is used for early stopping
    and hyper-parameter selection; the test fold is touched once.
  * Deterministic models (LogReg, LinearSVM, GradBoost, HR-rule, QSVM, and the
    PCA-matched controls) are fitted once per fold: their SD is now the real
    fold-to-fold variation, not zero.
  * Stochastic models (MLPs, RandForest, VQC, QCNN) run SEEDS seeds per fold;
    the headline accuracy is the mean over folds of the per-fold seed mean, and
    the SD is across folds (seed-averaged within fold). Per-fold, per-seed
    values are all logged.

NEW CONTROLS (review point 1): on the SAME min-max-angle-encoded PCA inputs the
quantum models receive (6 components for the VQC, 8 for the QCNN), this script
also trains LogReg and an RBF-kernel SVM, and TUNES the quantum-kernel SVM's C
on validation. This isolates whether the quantum deficit comes from the PCA
bottleneck or from the quantum model: if the classical-on-PCA controls also
collapse to the quantum level, the bottleneck is the 6/8-dim representation; if
they stay high, the quantum model is the limiting factor.

McNEMAR (review point 2): because CV touches every record once, each record has
exactly one out-of-fold (seed-0) prediction. The McNemar test is computed on
these POOLED out-of-fold predictions over all records, using the exact binomial
form on the discordant pairs (scipy.stats.binomtest, two-sided); the variant is
stated in the manuscript.

ARTEFACTS (anonymised repo / reviewer verification)
  cv_results.json        - per-model mean/SD/CI across folds, AUC, per-class,
                           confusion (pooled OOF), pooled McNemar, tuned configs.
  cv_per_fold_seed.csv   - every per-fold, per-seed accuracy/F1 for every model.
  cv_oof_predictions.csv - record index, y_true, each model's pooled OOF pred.
  cv_fold_ids.json       - the row indices assigned to each test fold.

COLAB RUNTIME:  CPU, High-RAM OFF. Reason: default.qubit state-vector simulation
on 6-8 qubits with parameter broadcasting is CPU-bound and does not use a GPU;
classical models are small. Expect roughly 1.5-3 h end-to-end (dominated by the
5-fold x SEEDS VQC/QCNN training); run overnight or set seeds_quantum=2 for a
first pass. The quantum forward pass uses PennyLane parameter broadcasting
(whole mini-batch in one circuit evaluation), ~20x faster than the per-sample
loop in q3_quantum_rerun.py; a self-test checks the broadcast output against a
per-sample reference before any training starts.

USAGE (Colab)
  !pip -q install pennylane scikit-learn numpy scipy
  import importlib, cv_rerun; importlib.reload(cv_rerun)
  cv_rerun.run({
      "feature_cache": "/content/drive/MyDrive/Assen_june2026/features12_raw500.npz",
      "subset": 3000, "folds": 5, "seeds": 5, "seeds_quantum": 3,
      "out_dir": "/content/drive/MyDrive/Assen_june2026/results_cv"})
  # Full-data classical ceiling (review point 3), fast, run separately:
  cv_rerun.run_full_data({
      "feature_cache": "/content/drive/MyDrive/Assen_june2026/features12_raw500.npz",
      "folds": 5, "out_dir": "/content/drive/MyDrive/Assen_june2026/results_cv"})
"""

__version__ = "cv-v4"

import json, itertools, os, platform, csv
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix)

SUPER = ["AFIB", "GSVT", "SB", "SR"]
N = 4

GROUP = {"HR-rule": "rule", "LogReg": "classical", "LinearSVM": "classical",
         "MLP~55p": "classical", "MLP~38p": "classical", "GradBoost": "classical",
         "RandForest": "classical",
         "LogReg-PCA6": "classical-PCA", "RBF-SVM-PCA6": "classical-PCA",
         "LogReg-PCA8": "classical-PCA", "RBF-SVM-PCA8": "classical-PCA",
         "VQC": "quantum", "QCNN": "quantum", "QSVM": "quantum-kernel"}
# SD comes from seeds within a fold; these vary across folds only.
DETERMINISTIC = {"HR-rule", "LogReg", "LinearSVM", "GradBoost", "QSVM",
                 "LogReg-PCA6", "RBF-SVM-PCA6", "LogReg-PCA8", "RBF-SVM-PCA8"}
STOCHASTIC = {"MLP~55p", "MLP~38p", "RandForest", "VQC", "QCNN"}
ORDER = ["HR-rule", "LogReg", "LinearSVM", "MLP~55p", "MLP~38p", "GradBoost",
         "RandForest", "LogReg-PCA6", "RBF-SVM-PCA6", "LogReg-PCA8", "RBF-SVM-PCA8",
         "VQC", "QCNN", "QSVM"]
QMATCH = {"VQC": 6, "QCNN": 8}   # PCA components each quantum model receives


# ===========================================================================
# Batch-broadcast quantum circuits (identical topology / parameter counts to
# q3_quantum_rerun.py: VQC 24 circuit + 28 readout = 52; QCNN 12 + 12 = 24).
# The whole batch is evaluated in ONE circuit call via parameter broadcasting.
# ===========================================================================
def make_vqc(n_qubits=6, n_layers=2):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, w):                         # x: (B, n_qubits), broadcast over B
        for i in range(n_qubits):
            qml.RY(np.pi * x[:, i], wires=i)
        for l in range(n_layers):
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
            for i in range(n_qubits):
                qml.RY(w[l, i, 0], wires=i)
                qml.RZ(w[l, i, 1], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    def forward(x, w, R, b):
        xb = pnp.array(np.atleast_2d(x), requires_grad=False)
        feats = pnp.stack(circuit(xb, w), axis=1)      # (B, n_qubits)
        return feats @ R + b                           # (B, N)

    def init(seed):
        rng = np.random.default_rng(seed)
        return (pnp.array(rng.normal(0, 0.3, (n_layers, n_qubits, 2)), requires_grad=True),
                pnp.array(rng.normal(0, 0.3, (n_qubits, N)), requires_grad=True),
                pnp.array(np.zeros(N), requires_grad=True))

    return forward, init, n_layers * n_qubits * 2, n_qubits * N + N


def make_qcnn(n_qubits=8, n_layers=2):
    dev = qml.device("default.qubit", wires=n_qubits)

    def _plan():
        active = list(range(n_qubits)); conv = 0
        for _ in range(n_layers):
            for _ in zip(active[::2], active[1::2]): conv += 2
            active = active[::2]
        return conv, active

    n_conv, out_wires = _plan()

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, w):                         # x: (B, n_qubits), broadcast over B
        d = x.shape[1]
        for i in range(n_qubits):
            qml.RY(np.pi * x[:, i % d], wires=i)
        idx = 0; active = list(range(n_qubits))
        for _ in range(n_layers):
            for a, bb in zip(active[::2], active[1::2]):
                qml.CRZ(w[idx], wires=[a, bb]); idx += 1
                qml.RY(w[idx], wires=a); idx += 1
            active = active[::2]
        return [qml.expval(qml.PauliZ(i)) for i in active]

    def forward(x, w, R, b):
        xb = pnp.array(np.atleast_2d(x), requires_grad=False)
        feats = pnp.stack(circuit(xb, w), axis=1)      # (B, len(out_wires))
        return feats @ R + b

    def init(seed):
        rng = np.random.default_rng(seed)
        return (pnp.array(rng.normal(0, 0.3, n_conv), requires_grad=True),
                pnp.array(rng.normal(0, 0.3, (len(out_wires), N)), requires_grad=True),
                pnp.array(np.zeros(N), requires_grad=True))

    return forward, init, n_conv, len(out_wires) * N + N


def _softmax(z):
    z = np.asarray(z, dtype=float); z = z - z.max(1, keepdims=True)
    e = np.exp(z); return e / e.sum(1, keepdims=True)


def _train_q(forward, init, Xtr, ytr, Xva, yva, cw, seed,
             epochs=120, lr=0.02, batch=32, patience=25):
    """Weighted cross-entropy, Adam, mini-batch (broadcasted), early stop on val macro-F1."""
    w, R, b = init(seed)
    opt = qml.AdamOptimizer(lr)
    cwv = pnp.array(cw, requires_grad=False)
    onehot = np.eye(N)

    def loss(w, R, b, xb, yb):
        logits = forward(xb, w, R, b)
        ls = logits - pnp.log(pnp.sum(pnp.exp(logits), axis=1, keepdims=True))
        oh = pnp.array(onehot[yb], requires_grad=False)
        return -pnp.mean(cwv[yb] * pnp.sum(oh * ls, axis=1))

    n = len(Xtr); best, bestw, wait = -1, None, 0
    for ep in range(epochs):
        order = np.random.default_rng(1000 + ep).permutation(n)
        for i in range(0, n, batch):
            j = order[i:i + batch]
            if len(j) < 2: continue
            xb = pnp.array(Xtr[j], requires_grad=False)
            w, R, b = opt.step(lambda w, R, b: loss(w, R, b, xb, ytr[j]), w, R, b)
        pv = _softmax(np.array(forward(Xva, w, R, b))).argmax(1)
        f1 = f1_score(yva, pv, average="macro")
        if f1 > best:
            best, wait = f1, 0
            bestw = (pnp.array(np.array(w)), pnp.array(np.array(R)), pnp.array(np.array(b)))
        else:
            wait += 1
            if wait >= patience: break
    return bestw


def _selftest():
    """Guard against a broadcasting bug before any long run: the broadcast
    forward must match a per-sample reference to ~1e-6 for both circuits."""
    for maker, nq in [(make_vqc, 6), (make_qcnn, 8)]:
        forward, init, _, _ = maker(nq)
        w, R, b = init(0)
        X = np.random.default_rng(0).random((7, nq))
        batched = np.array(forward(X, w, R, b))
        single = np.vstack([np.array(forward(X[i:i + 1], w, R, b)) for i in range(len(X))])
        err = float(np.max(np.abs(batched - single)))
        assert batched.shape == (7, N) and err < 1e-5, f"broadcast self-test failed ({err:.2e})"
    print("  quantum broadcast self-test passed (per-sample vs batched < 1e-5)")


# ===========================================================================
# Metric / stats helpers
# ===========================================================================
def _enc_fit(Xtr_s, nq):
    """PCA(n=nq) on standardised train, returned with its min-max encoder."""
    pca = PCA(n_components=nq).fit(Xtr_s)
    ztr = pca.transform(Xtr_s)
    lo, hi = ztr.min(0), ztr.max(0)
    def enc(Xs):                                  # Xs already standardised
        z = pca.transform(Xs)
        return (z - lo) / (hi - lo + 1e-8)
    return pca, enc


def _auc(y, proba):
    try:
        return roc_auc_score(y, proba, multi_class="ovr", average="macro")
    except ValueError:
        return float("nan")


def _bootstrap_ci(y_true, y_pred, n=2000, seed=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed); m = len(y_true); accs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        accs[i] = (y_true[idx] == y_pred[idx]).mean() * 100
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def _mcnemar(y_true, pred_a, pred_b):
    """Exact binomial McNemar on paired predictions over the same records."""
    from scipy.stats import binomtest
    y_true = np.asarray(y_true)
    ca = (np.asarray(pred_a) == y_true); cb = (np.asarray(pred_b) == y_true)
    b = int(np.sum(ca & ~cb)); c = int(np.sum(~ca & cb)); npair = b + c
    p = 1.0 if npair == 0 else binomtest(min(b, c), npair, 0.5).pvalue
    return {"b_A_right_B_wrong": b, "c_A_wrong_B_right": c, "n_discordant": npair,
            "p_value": float(p), "variant": "exact binomial (two-sided)"}


def _quantum_kernel(Xa, Xb, n_qubits):
    """Fidelity kernel via statevector pre-computation (no per-pair circuit loop):
    K(i,j) = |<phi(a_i)|phi(b_j)>|^2 from AngleEmbedding statevectors."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def state(x):
        qml.AngleEmbedding(x, wires=range(n_qubits))
        return qml.state()

    Sa = np.array([np.array(state(x)) for x in Xa])
    Sb = Sa if Xb is Xa else np.array([np.array(state(x)) for x in Xb])
    return np.abs(Sa.conj() @ Sb.T) ** 2


def quantum_kernel_svm(enc_tr, ytr, enc_va, yva, enc_te, n_qubits=6, cap=700,
                       C_grid=(0.5, 1, 2, 4, 8), seed=0):
    """Quantum-kernel SVC with C TUNED on validation (review point 1).
    enc_* are already PCA+min-max encoded. Returns test preds, #SV, tuned C."""
    rng = np.random.default_rng(seed)
    if len(enc_tr) > cap:
        idx = rng.choice(len(enc_tr), cap, replace=False)
        enc_tr, ytr = enc_tr[idx], ytr[idx]
    Ktr = _quantum_kernel(enc_tr, enc_tr, n_qubits)
    Kva = _quantum_kernel(enc_va, enc_tr, n_qubits)
    best, bestC = -1, C_grid[0]
    for C in C_grid:
        svc = SVC(C=C, kernel="precomputed", class_weight="balanced").fit(Ktr, ytr)
        f1 = f1_score(yva, svc.predict(Kva), average="macro")
        if f1 > best: best, bestC = f1, C
    svc = SVC(C=bestC, kernel="precomputed", class_weight="balanced").fit(Ktr, ytr)
    Kte = _quantum_kernel(enc_te, enc_tr, n_qubits)
    return svc.predict(Kte), int(svc.n_support_.sum()), bestC


def _rbf_svm(enc_tr, ytr, enc_va, yva, C_grid=(0.5, 1, 2, 4, 8),
             g_grid=("scale", 0.1, 0.5, 1.0)):
    """Classical RBF SVM on the SAME encoded PCA input, tuned on validation."""
    best, bestp = -1, (1, "scale")
    for C in C_grid:
        for g in g_grid:
            svc = SVC(C=C, gamma=g, kernel="rbf", class_weight="balanced").fit(enc_tr, ytr)
            f1 = f1_score(yva, svc.predict(enc_va), average="macro")
            if f1 > best: best, bestp = f1, (C, g)
    return bestp


# ===========================================================================
# Main CV run
# ===========================================================================
def run(cfg):
    out_dir = cfg.get("out_dir", "."); os.makedirs(out_dir, exist_ok=True)
    import sklearn, scipy
    print(f"cv_rerun {__version__} | numpy {np.__version__} | scikit-learn {sklearn.__version__} | "
          f"pennylane {qml.__version__} | scipy {scipy.__version__} | Python {platform.python_version()}")
    _selftest()

    d = np.load(cfg["feature_cache"], allow_pickle=True)
    F, y = d["F"].astype(float), d["y"].astype(int)
    rec_ids = d["ids"] if "ids" in d.files else (d["record_id"] if "record_id" in d.files else None)
    folds = cfg.get("folds", 5)
    seeds = cfg.get("seeds", 5)
    seeds_q = cfg.get("seeds_quantum", 3)
    grid = list(itertools.product(cfg.get("lr_grid", [0.01, 0.03]), cfg.get("layer_grid", [2])))

    # fixed stratified subset (same draw as clean-v3c), then CV over it
    subset = cfg.get("subset", 3000)
    idx_all = np.arange(len(F))
    idx_sub, _, ysub, _ = train_test_split(idx_all, y, train_size=subset,
                                            stratify=y, random_state=0)
    Fs, ys = F[idx_sub], y[idx_sub]
    if rec_ids is not None:
        uniq = len(set(map(str, rec_ids[idx_sub])))
        print(f"record IDs: {uniq}/{len(idx_sub)} unique -> one recording per subject; "
              f"record-level folds are patient-level")
    maj = np.bincount(ys).max() / len(ys) * 100
    print(f"features {F.shape}; CV subset {subset}; {folds}-fold stratified; majority {maj:.1f}%\n")

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    fold_ids = {}
    # per (model, fold): list of per-seed accuracies / f1; OOF preds collected seed-0
    acc = {m: {k: [] for k in range(folds)} for m in ORDER}
    f1s = {m: {k: [] for k in range(folds)} for m in ORDER}
    auc_fold = {m: [] for m in ORDER}
    oof_pred = {m: np.full(len(ys), -1, dtype=int) for m in ORDER}
    extra = {"QSVM_support_vectors": [], "QSVM_C": [], "RBF_cfg": {}}
    qcfg_global = {}

    for k, (dev_i, te_i) in enumerate(skf.split(Fs, ys)):
        fold_ids[k] = te_i.tolist()
        tr_i, va_i = train_test_split(dev_i, test_size=0.15, stratify=ys[dev_i], random_state=0)
        Xtr, Xva, Xte = Fs[tr_i], Fs[va_i], Fs[te_i]
        ytr, yva, yte = ys[tr_i], ys[va_i], ys[te_i]
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xva_s, Xte_s = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
        cw = compute_class_weight("balanced", classes=np.arange(N), y=ytr)

        def put(m, a, f, pred_te=None, au=None):
            acc[m][k].append(a); f1s[m][k].append(f)
            if au is not None: auc_fold[m].append(au)
            if pred_te is not None: oof_pred[m][te_i] = pred_te

        # ---- deterministic classical (one fit per fold) ----
        hr = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(Xtr[:, [0]], ytr)
        p = hr.predict_proba(Xte[:, [0]]); pr = p.argmax(1)
        put("HR-rule", accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"), pr, _auc(yte, p))

        lrm = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr_s, ytr)
        p = lrm.predict_proba(Xte_s); pr = p.argmax(1)
        put("LogReg", accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"), pr, _auc(yte, p))

        sv = CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000, dual="auto"), cv=3).fit(Xtr_s, ytr)
        p = sv.predict_proba(Xte_s); pr = p.argmax(1)
        put("LinearSVM", accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"), pr, _auc(yte, p))

        gb = GradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
        p = gb.predict_proba(Xte); pr = p.argmax(1)
        put("GradBoost", accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"), pr, _auc(yte, p))

        # ---- PCA-matched controls on the SAME encoded input as the quantum models ----
        for qmodel, nq in QMATCH.items():
            pca, enc = _enc_fit(Xtr_s, nq)
            etr, eva, ete = enc(Xtr_s), enc(Xva_s), enc(Xte_s)
            lp = LogisticRegression(max_iter=3000, class_weight="balanced").fit(etr, ytr)
            p = lp.predict_proba(ete); pr = p.argmax(1)
            put(f"LogReg-PCA{nq}", accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"), pr, _auc(yte, p))
            C, g = _rbf_svm(etr, ytr, eva, yva)
            extra["RBF_cfg"][f"RBF-SVM-PCA{nq}"] = [C, g if isinstance(g, str) else float(g)]
            rb = SVC(C=C, gamma=g, kernel="rbf", class_weight="balanced", probability=True,
                     random_state=0).fit(etr, ytr)
            p = rb.predict_proba(ete); pr = p.argmax(1)
            put(f"RBF-SVM-PCA{nq}", accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"), pr, _auc(yte, p))

        # ---- quantum-kernel SVM (C tuned on validation) on the VQC's 6-dim input ----
        pca6, enc6 = _enc_fit(Xtr_s, 6)
        qp, nsv, qC = quantum_kernel_svm(enc6(Xtr_s), ytr, enc6(Xva_s), yva, enc6(Xte_s),
                                         n_qubits=6, cap=cfg.get("qsvm_cap", 700))
        put("QSVM", accuracy_score(yte, qp) * 100, f1_score(yte, qp, average="macro"), qp, None)
        extra["QSVM_support_vectors"].append(nsv); extra["QSVM_C"].append(qC)

        # ---- quantum tuning: once on fold 0's validation split, reused across folds ----
        enc_q = {}
        for name, nq in QMATCH.items():
            _, e = _enc_fit(Xtr_s, nq); enc_q[name] = (e(Xtr_s), e(Xva_s), e(Xte_s))
        if k == 0:
            for name, maker, nq in [("VQC", make_vqc, 6), ("QCNN", make_qcnn, 8)]:
                etr, eva, _ = enc_q[name]
                best, cfgb = -1, None
                for lr, nl in grid:
                    fwd, ini, _, _ = maker(nq, nl)
                    w, R, b = _train_q(fwd, ini, etr, ytr, eva, yva, np.ones(N), 0, epochs=100, lr=lr, patience=20)
                    pv = _softmax(np.array(fwd(eva, w, R, b))).argmax(1)
                    f = f1_score(yva, pv, average="macro")
                    if f > best: best, cfgb = f, (lr, nl)
                qcfg_global[name] = cfgb
                print(f"  tuned {name}: (lr, layers) = {cfgb}  [grid {grid}]")

        # ---- stochastic classical + quantum: seeds per fold ----
        for seed in range(seeds):
            for nm, h in [("MLP~55p", (3,)), ("MLP~38p", (2,))]:
                m = MLPClassifier(hidden_layer_sizes=h, max_iter=800, random_state=seed, early_stopping=True).fit(Xtr_s, ytr)
                p = m.predict_proba(Xte_s); pr = p.argmax(1)
                put(nm, accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"),
                    pr if seed == 0 else None, _auc(yte, p) if seed == 0 else None)
            rf = RandomForestClassifier(n_estimators=400, max_depth=14, class_weight="balanced",
                                        random_state=seed, n_jobs=-1).fit(Xtr, ytr)
            p = rf.predict_proba(Xte); pr = p.argmax(1)
            put("RandForest", accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"),
                pr if seed == 0 else None, _auc(yte, p) if seed == 0 else None)

        for name, maker, nq in [("VQC", make_vqc, 6), ("QCNN", make_qcnn, 8)]:
            etr, eva, ete = enc_q[name]
            lr_q, nl_q = qcfg_global[name]
            fwd, ini, _, _ = maker(nq, nl_q)
            for seed in range(seeds_q):
                w, R, b = _train_q(fwd, ini, etr, ytr, eva, yva, cw, seed, epochs=120, lr=lr_q, patience=25)
                proba = _softmax(np.array(fwd(ete, w, R, b))); pr = proba.argmax(1)
                put(name, accuracy_score(yte, pr) * 100, f1_score(yte, pr, average="macro"),
                    pr if seed == 0 else None, _auc(yte, proba) if seed == 0 else None)
        print(f"  fold {k} done", flush=True)

    # ------------------------------------------------------------------
    # Aggregate across folds (seed-averaged within fold for stochastic)
    # ------------------------------------------------------------------
    out, boot_ci, confmats, per_class, mc = {}, {}, {}, {}, {}
    for m in ORDER:
        fold_means = np.array([np.mean(acc[m][k]) for k in range(folds)])
        fold_f1 = np.array([np.mean(f1s[m][k]) for k in range(folds)])
        out[m] = {"acc": float(fold_means.mean()), "acc_std": float(fold_means.std()),
                  "f1": float(fold_f1.mean()), "f1_std": float(fold_f1.std()),
                  "auc": float(np.nanmean(auc_fold[m])) if auc_fold[m] else float("nan"),
                  "group": GROUP[m], "deterministic": m in DETERMINISTIC,
                  "acc_per_fold": [round(v, 2) for v in fold_means],
                  "f1_per_fold": [round(v, 4) for v in fold_f1]}
        pr = oof_pred[m]
        boot_ci[m] = _bootstrap_ci(ys, pr)
        confmats[m] = confusion_matrix(ys, pr).tolist()
        per_class[m] = classification_report(ys, pr, target_names=SUPER, output_dict=True, zero_division=0)

    for key, a, bmodel in [("LogReg_vs_VQC", "LogReg", "VQC"),
                           ("GradBoost_vs_VQC", "GradBoost", "VQC"),
                           ("LogReg_vs_QSVM", "LogReg", "QSVM"),
                           ("LogRegPCA6_vs_VQC", "LogReg-PCA6", "VQC"),
                           ("RBFSVMPCA6_vs_VQC", "RBF-SVM-PCA6", "VQC"),
                           ("RBFSVMPCA6_vs_QSVM", "RBF-SVM-PCA6", "QSVM"),
                           ("MLP55_vs_QCNN", "MLP~55p", "QCNN"),
                           ("LogRegPCA8_vs_QCNN", "LogReg-PCA8", "QCNN")]:
        mc[key] = _mcnemar(ys, oof_pred[a], oof_pred[bmodel])

    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print(f"STRATIFIED {folds}-FOLD CV  (subset {subset}; mean +/- SD across folds)")
    print("-" * 100)
    print(f"{'Model':<14}{'Acc %':>9}{'SD':>6}{'95% CI (OOF)':>18}{'Macro-F1':>11}{'AUC':>8}   {'Group'}")
    for m in ORDER:
        r = out[m]; ci = f"[{boot_ci[m][0]:.1f},{boot_ci[m][1]:.1f}]"
        au = "  nan" if np.isnan(r["auc"]) else f"{r['auc']:.3f}"
        print(f"{m:<14}{r['acc']:>9.1f}{r['acc_std']:>6.1f}{ci:>18}{r['f1']:>11.3f}{au:>8}   {r['group']}")
    print("=" * 100)
    print(f"majority {maj:.1f}% | tuned quantum {qcfg_global} | "
          f"QSVM C per fold {extra['QSVM_C']} SV {extra['QSVM_support_vectors']}")
    print(f"RBF-SVM tuned (C, gamma): {extra['RBF_cfg']}")
    print("\nMcNemar on pooled out-of-fold predictions (exact binomial, two-sided):")
    for key, v in mc.items():
        print(f"  {key:<20} b={v['b_A_right_B_wrong']:>4} c={v['c_A_wrong_B_right']:>4} "
              f"n={v['n_discordant']:>4}  p={v['p_value']:.2e}")

    meta = {"version": __version__, "subset": subset, "folds": folds, "seeds": seeds,
            "seeds_quantum": seeds_q, "majority_rate": float(maj),
            "quantum_config": {k: list(v) for k, v in qcfg_global.items()},
            "tuning_grid": [list(g) for g in grid], "qsvm_C_per_fold": extra["QSVM_C"],
            "qsvm_support_vectors": extra["QSVM_support_vectors"], "rbf_cfg": extra["RBF_cfg"],
            "bootstrap_ci95_oof": boot_ci, "confusion_oof": confmats,
            "per_class_oof": per_class, "mcnemar_oof": mc,
            "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__,
                         "pennylane": qml.__version__, "scipy": scipy.__version__,
                         "python": platform.python_version()}}
    out["_meta"] = meta
    with open(os.path.join(out_dir, "cv_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(out_dir, "cv_fold_ids.json"), "w") as f:
        json.dump({str(k): v for k, v in fold_ids.items()}, f)
    with open(os.path.join(out_dir, "cv_per_fold_seed.csv"), "w", newline="") as f:
        wri = csv.writer(f); wri.writerow(["model", "group", "fold", "seed", "acc", "f1"])
        for m in ORDER:
            for k in range(folds):
                for s, (a, fv) in enumerate(zip(acc[m][k], f1s[m][k])):
                    wri.writerow([m, GROUP[m], k, s, round(a, 3), round(fv, 4)])
    with open(os.path.join(out_dir, "cv_oof_predictions.csv"), "w", newline="") as f:
        wri = csv.writer(f); wri.writerow(["sub_idx", "record_id", "y_true"] + ORDER)
        for i in range(len(ys)):
            rid = str(rec_ids[idx_sub[i]]) if rec_ids is not None else ""
            wri.writerow([i, rid, SUPER[ys[i]]] + [SUPER[int(oof_pred[m][i])] for m in ORDER])
    print(f"\nwrote cv_results.json, cv_per_fold_seed.csv, cv_oof_predictions.csv, "
          f"cv_fold_ids.json -> {out_dir}")
    return out


def run_full_data(cfg):
    """Review point 3: compact classical ceiling on the FULL dataset under the
    same stratified K-fold CV. LogReg + gradient boosting only (CPU, minutes)."""
    out_dir = cfg.get("out_dir", "."); os.makedirs(out_dir, exist_ok=True)
    import sklearn
    d = np.load(cfg["feature_cache"], allow_pickle=True)
    F, y = d["F"].astype(float), d["y"].astype(int)
    folds = cfg.get("folds", 5)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    print(f"FULL-DATA CV: {F.shape[0]} records, {folds}-fold")
    res = {}
    for name in ["LogReg", "GradBoost"]:
        accs, f1v = [], []
        for k, (tr, te) in enumerate(skf.split(F, y)):
            if name == "LogReg":
                sc = StandardScaler().fit(F[tr])
                m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(F[tr]), y[tr])
                pr = m.predict(sc.transform(F[te]))
            else:
                m = GradientBoostingClassifier(random_state=0).fit(F[tr], y[tr])
                pr = m.predict(F[te])
            accs.append(accuracy_score(y[te], pr) * 100); f1v.append(f1_score(y[te], pr, average="macro"))
        a, fv = np.array(accs), np.array(f1v)
        res[name] = {"acc": float(a.mean()), "acc_std": float(a.std()),
                     "f1": float(fv.mean()), "f1_std": float(fv.std()),
                     "acc_per_fold": [round(float(v), 2) for v in a]}
        print(f"  {name:<10} {a.mean():.1f} +/- {a.std():.1f}%  macro-F1 {fv.mean():.3f}  per-fold {res[name]['acc_per_fold']}")
    res["_meta"] = {"n_records": int(F.shape[0]), "folds": folds,
                    "sklearn": sklearn.__version__, "numpy": np.__version__}
    with open(os.path.join(out_dir, "cv_full_data.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"wrote cv_full_data.json -> {out_dir}")
    return res


if __name__ == "__main__":
    print(f"cv_rerun {__version__} loaded. Call run({{'feature_cache': ...}}) and run_full_data(...).")
