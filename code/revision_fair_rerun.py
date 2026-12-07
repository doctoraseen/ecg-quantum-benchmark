"""
revision_fair_rerun.py  --  BSPC R1 CLEAN re-run (v3).

WHY THIS VERSION EXISTS
-----------------------
The R1 reviewer and the confidential editor note questioned the reported
variability: deterministic linear models showed SDs (+/-0.2%) that fit neither
a fixed test split (expected SD ~ 0) nor a changing one (~1.3% on 600 records),
and per-seed ranges that were hard to reconcile. The previous script changed the
subset AND the test split with every seed (random_state=seed), which is what made
those SDs ambiguous.

This version uses a SINGLE, FIXED split so the reported statistics are
unambiguous and verifiable:

  * One stratified 3,000-record subset is drawn once (random_state=0).
  * From it, ONE fixed test set (600 records) and ONE fixed train/val split
    (1,950 / 450) are created once (random_state=0) and reused by EVERY model
    and EVERY seed.
  * Seeds therefore vary ONLY the stochastic model initialisation.
      - Deterministic models (logistic regression, linear SVM, gradient boosting,
        heart-rate rule, quantum-kernel SVM) are fitted ONCE: their SD is 0 by
        construction on a fixed split, exactly as the reviewer expects.
      - Stochastic models (MLPs, random forest, VQC, QCNN) are run over 5 seeds;
        every per-seed value is logged.

WHAT IT SAVES (for the reviewer / anonymised repo; addresses R1-M1, M2, M3, M8, M9)
  revision_results.json      - means, SDs, bootstrap 95% CIs, AUC, per-class,
                               confusion matrices, McNemar tests, tuned configs.
  per_seed_table.csv         - every per-seed accuracy/F1 for every model.
  test_predictions.csv       - y_true and each model's y_pred on the fixed test set.
  split_record_ids.json      - row indices (and record IDs if present) of the
                               fixed train/val/test split, so the split is
                               exactly reproducible.

Reuses the circuit builders in q3_quantum_rerun.py (keep both files together).

COLAB RUNTIME:  CPU (High-RAM not needed). default.qubit state-vector simulation
on 6-8 qubits does not benefit from a GPU. Expect roughly 20-40 min end-to-end,
dominated by the VQC/QCNN 5-seed training and the quantum-kernel matrix.

USAGE (Colab)
  !pip -q install pennylane scikit-learn numpy scipy
  import importlib, q3_quantum_rerun, revision_fair_rerun as rev
  importlib.reload(q3_quantum_rerun); importlib.reload(rev)
  rev.run({"feature_cache": "/content/drive/MyDrive/Assen_june2026/features12_raw500.npz",
           "subset": 3000, "seeds": 5,
           "out_dir": "/content/drive/MyDrive/Assen_june2026/results"})
"""

import json, itertools, os, platform, csv
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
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
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix)

import q3_quantum_rerun as q3   # make_vqc, make_qcnn, _train, _softmax

__version__ = "clean-v3c"     # v3c: batch-broadcast quantum training + per-seed resume checkpoint

SUPER = ["AFIB", "GSVT", "SB", "SR"]
N = 4

# Which models are deterministic on a fixed split (fitted once, SD = 0 by design)
DETERMINISTIC = {"HR-rule", "LogReg", "LinearSVM", "GradBoost", "QSVM"}
STOCHASTIC = {"MLP~55p", "MLP~38p", "RandForest", "VQC", "QCNN"}
GROUP = {"HR-rule": "rule", "LogReg": "classical", "LinearSVM": "classical",
         "MLP~55p": "classical", "MLP~38p": "classical", "GradBoost": "classical",
         "RandForest": "classical", "VQC": "quantum", "QCNN": "quantum",
         "QSVM": "quantum-kernel"}
ORDER = ["HR-rule", "LogReg", "LinearSVM", "MLP~55p", "MLP~38p", "GradBoost",
         "RandForest", "VQC", "QCNN", "QSVM"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _metrics(y, proba):
    """Accuracy (%), macro-F1, macro-OVR AUC, and the hard predictions."""
    pred = proba.argmax(1)
    try:
        auc = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    return accuracy_score(y, pred) * 100, f1_score(y, pred, average="macro"), auc, pred


def _bootstrap_ci(y_true, y_pred, n=2000, seed=0):
    """95% bootstrap CI (percentile) for accuracy on the FIXED test set.
    Quantifies test-set sampling uncertainty without changing the split."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    m = len(y_true)
    accs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        accs[i] = (y_true[idx] == y_pred[idx]).mean() * 100
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def _mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar test on paired predictions over the same fixed test set.
    Returns the discordant counts (b, c) and the two-sided exact p-value."""
    from scipy.stats import binomtest
    y_true = np.asarray(y_true)
    ca, cb = (np.asarray(pred_a) == y_true), (np.asarray(pred_b) == y_true)
    b = int(np.sum(ca & ~cb))      # A right, B wrong
    c = int(np.sum(~ca & cb))      # A wrong, B right
    npair = b + c
    p = 1.0 if npair == 0 else binomtest(min(b, c), npair, 0.5).pvalue
    return {"b_A_right_B_wrong": b, "c_A_wrong_B_right": c, "p_value": float(p)}


def _enc(pca, sc, X):
    """PCA to n_qubits then min-max to [0, 1] for angle encoding to [0, pi]."""
    z = pca.transform(sc.transform(X))
    lo, hi = z.min(0), z.max(0)
    return (z - lo) / (hi - lo + 1e-8)


def quantum_kernel_svm(Xtr, ytr, Xte, n_qubits=6, cap=700, seed=0):
    """Fidelity-kernel SVM: convex SVC on a precomputed quantum kernel.
    Deterministic given the (capped) training set; the cap subsample uses a
    fixed seed so the whole model is reproducible."""
    rng = np.random.default_rng(seed)
    if len(Xtr) > cap:
        idx = rng.choice(len(Xtr), cap, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def state(x):
        qml.AngleEmbedding(x, wires=range(n_qubits))
        return qml.state()

    # Precompute each sample's state vector ONCE, then form the fidelity kernel
    # K(a,b) = |<psi(b)|psi(a)>|^2 as inner products in NumPy. This is identical
    # to encoding a and un-encoding b, but ~1000x faster than an O(n^2) circuit loop.
    print(f"    QSVM: computing {len(Xtr)} train + {len(Xte)} test state vectors...", flush=True)
    Str = np.stack([np.asarray(state(x)) for x in Xtr])     # (n_tr, 2^q) complex
    Ste = np.stack([np.asarray(state(x)) for x in Xte])     # (n_te, 2^q) complex
    Ktr = np.abs(Str.conj() @ Str.T) ** 2                   # (n_tr, n_tr)
    Kte = np.abs(Ste.conj() @ Str.T) ** 2                   # (n_te, n_tr)
    svc = SVC(kernel="precomputed", class_weight="balanced").fit(Ktr, ytr)
    pred = svc.predict(Kte)
    return pred, int(svc.n_support_.sum())           # predictions + #support vectors


def _tune_quantum(maker, nq, Xtr, ytr, Xva, yva, grid):
    """Select (lr, layers) on the fixed validation set (seed-0 init). Documents
    the search grid for R1-M1."""
    best, best_cfg = -1, None
    for lr, nl in grid:
        forward, init, n_var, n_class = maker(nq, nl)
        w, R, b = q3._train(forward, init, Xtr, ytr, Xva, yva,
                            np.ones(N), 0, epochs=100, lr=lr, patience=20)
        pv = q3._softmax(np.array(forward(pnp.array(Xva, requires_grad=False), w, R, b))).argmax(1)
        f1 = f1_score(yva, pv, average="macro")
        if f1 > best:
            best, best_cfg = f1, (lr, nl)
    return best_cfg


# ---------------------------------------------------------------------------
def run(cfg):
    out_dir = cfg.get("out_dir", ".")
    os.makedirs(out_dir, exist_ok=True)
    import sklearn, scipy
    print(f"versions: numpy {np.__version__} | scikit-learn {sklearn.__version__} | "
          f"pennylane {qml.__version__} | scipy {scipy.__version__} | Python {platform.python_version()}")

    d = np.load(cfg["feature_cache"], allow_pickle=True)
    F, y = d["F"].astype(float), d["y"].astype(int)
    rec_ids = d["ids"] if "ids" in d.files else (d["record_id"] if "record_id" in d.files else None)
    subset = cfg.get("subset", 3000)
    seeds = cfg.get("seeds", 5)
    grid = list(itertools.product(cfg.get("lr_grid", [0.01, 0.03]), cfg.get("layer_grid", [2, 3])))
    maj = np.bincount(y).max() / len(y) * 100
    print(f"features {F.shape}; fixed subset {subset}; majority-class rate {maj:.1f}%")

    # ----- ONE fixed split, reused by every model and every seed -----
    idx_all = np.arange(len(F))
    idx_pool, _, ypool, _ = train_test_split(idx_all, y, train_size=subset,
                                             stratify=y, random_state=0)
    idx_dev, idx_te, ydev, yte = train_test_split(idx_pool, ypool, test_size=0.20,
                                                  stratify=ypool, random_state=0)
    idx_tr, idx_va, ytr, yva = train_test_split(idx_dev, ydev, test_size=0.1875,
                                                stratify=ydev, random_state=0)
    Xtr, Xva, Xte = F[idx_tr], F[idx_va], F[idx_te]
    print(f"FIXED split: train {len(Xtr)}, val {len(Xva)}, test {len(Xte)} "
          f"(identical for all models and seeds)\n")

    sc = StandardScaler().fit(Xtr)                 # fitted on TRAIN only (no leakage)
    Xtr_s, Xva_s, Xte_s = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    cw = compute_class_weight("balanced", classes=np.arange(N), y=ytr)

    # save the split IDs so the exact split is reproducible / releasable
    split_ids = {"train": idx_tr.tolist(), "val": idx_va.tolist(), "test": idx_te.tolist()}
    if rec_ids is not None:
        split_ids["record_id_test"] = [str(rec_ids[i]) for i in idx_te]
    with open(os.path.join(out_dir, "split_record_ids.json"), "w") as f:
        json.dump(split_ids, f)

    # accumulators (seed-keyed so a resumed run can skip finished seeds)
    preds = {m: {} for m in ORDER}          # preds[model][seed] = hard predictions
    acc_seed = {m: {} for m in ORDER}       # acc_seed[model][seed] = accuracy %
    f1_seed = {m: {} for m in ORDER}
    auc_point = {}
    extra = {}                               # e.g. QSVM support-vector count
    qcfg = {}                                # tuned quantum (lr, layers)

    def _record(name, seed, proba=None, pred=None, auc=None):
        if pred is None:
            a, f, u, pred = _metrics(yte, proba)
        else:
            a = accuracy_score(yte, pred) * 100
            f = f1_score(yte, pred, average="macro")
            u = auc if auc is not None else float("nan")
        acc_seed[name][seed] = a
        f1_seed[name][seed] = f
        preds[name][seed] = np.asarray(pred)
        auc_point.setdefault(name, u)

    # checkpoint so a Colab disconnect resumes instead of restarting
    import pickle
    CKPT = os.path.join(out_dir, "_ckpt.pkl")

    def _save_ckpt():
        tmp = CKPT + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"preds": {m: {int(s): preds[m][s].tolist() for s in preds[m]} for m in preds},
                         "acc_seed": acc_seed, "f1_seed": f1_seed, "auc_point": auc_point,
                         "extra": extra, "qcfg": qcfg}, f)
        os.replace(tmp, CKPT)                # atomic: a disconnect mid-write can't corrupt it

    if os.path.exists(CKPT):
        with open(CKPT, "rb") as f:
            st = pickle.load(f)
        for m in st["preds"]:
            for s, arr in st["preds"][m].items():
                preds[m][int(s)] = np.array(arr)
            acc_seed[m].update({int(s): v for s, v in st["acc_seed"][m].items()})
            f1_seed[m].update({int(s): v for s, v in st["f1_seed"][m].items()})
        auc_point.update(st["auc_point"]); extra.update(st["extra"]); qcfg.update(st.get("qcfg", {}))
        print(f"resumed from checkpoint: det={'yes' if 0 in acc_seed['LogReg'] else 'no'}, "
              f"quantum seeds done={sorted(acc_seed['VQC'])}")

    # ---------- deterministic models: fit ONCE (skip if restored from checkpoint) ----------
    if 0 not in acc_seed["LogReg"]:
        hr = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(Xtr[:, [0]], ytr)
        _record("HR-rule", 0, proba=hr.predict_proba(Xte[:, [0]]))

        lrm = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr_s, ytr)
        _record("LogReg", 0, proba=lrm.predict_proba(Xte_s))

        svm = CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000, dual="auto"),
                                     cv=3).fit(Xtr_s, ytr)
        _record("LinearSVM", 0, proba=svm.predict_proba(Xte_s))

        gb = GradientBoostingClassifier(random_state=0).fit(Xtr, ytr)   # subsample=1.0 -> deterministic
        _record("GradBoost", 0, proba=gb.predict_proba(Xte))

        pca6 = PCA(n_components=6).fit(Xtr_s)                            # quantum-kernel SVM (convex)
        qpred, nsv = quantum_kernel_svm(_enc(pca6, sc, Xtr), ytr, _enc(pca6, sc, Xte),
                                        seed=0, cap=cfg.get("qsvm_cap", 700))
        _record("QSVM", 0, pred=qpred)
        extra["QSVM_support_vectors"] = nsv
        _save_ckpt()
    else:
        print("deterministic models restored from checkpoint")

    # ---------- quantum tuning (documented grid), selected on the fixed val set ----------
    pca_q = {nm: PCA(n_components=nq).fit(Xtr_s)
             for nm, nq in [("VQC", 6), ("QCNN", 8)]}
    if not qcfg:
        for name, maker, nq in [("VQC", q3.make_vqc, 6), ("QCNN", q3.make_qcnn, 8)]:
            qcfg[name] = _tune_quantum(maker, nq, _enc(pca_q[name], sc, Xtr), ytr,
                                       _enc(pca_q[name], sc, Xva), yva, grid)
            print(f"  {name}: tuned (lr, layers) = {qcfg[name]}  [grid {grid}]")
        _save_ckpt()
    else:
        print("quantum configs restored from checkpoint:", qcfg)

    # ---------- stochastic models: 5 seeds, FIXED data, init varies; resume per seed ----------
    for seed in range(seeds):
        if seed in acc_seed["VQC"]:                   # this seed already complete
            print(f"  seed {seed} already done (checkpoint)", flush=True); continue
        for nm, h in [("MLP~55p", (3,)), ("MLP~38p", (2,))]:
            m = MLPClassifier(hidden_layer_sizes=h, max_iter=800, random_state=seed,
                              early_stopping=True).fit(Xtr_s, ytr)
            _record(nm, seed, proba=m.predict_proba(Xte_s))

        rf = RandomForestClassifier(n_estimators=400, max_depth=14, class_weight="balanced",
                                    random_state=seed, n_jobs=-1).fit(Xtr, ytr)
        _record("RandForest", seed, proba=rf.predict_proba(Xte))

        for name, maker, nq in [("VQC", q3.make_vqc, 6), ("QCNN", q3.make_qcnn, 8)]:
            Xtr_e = _enc(pca_q[name], sc, Xtr)
            Xva_e = _enc(pca_q[name], sc, Xva)
            Xte_e = _enc(pca_q[name], sc, Xte)
            lr_q, nl_q = qcfg[name]
            forward, init, n_var, n_class = maker(nq, nl_q)
            w, R, b = q3._train(forward, init, Xtr_e, ytr, Xva_e, yva, cw, seed,
                               epochs=120, lr=lr_q, patience=25)
            proba = q3._softmax(np.array(forward(pnp.array(Xte_e, requires_grad=False), w, R, b)))
            _record(name, seed, proba=proba)
        _save_ckpt()
        print(f"  seed {seed} done", flush=True)

    # ---------------------------------------------------------------------
    # Aggregate, per-class, confusion, bootstrap CI, McNemar
    # ---------------------------------------------------------------------
    def _headline_seed(name):
        """Seed whose accuracy is closest to the mean (median-representative),
        used for the headline confusion matrix / per-class of stochastic models."""
        ss = sorted(acc_seed[name])
        a = np.array([acc_seed[name][s] for s in ss])
        return ss[int(np.argmin(np.abs(a - a.mean())))]

    out, per_class, per_class_avg, confmats, boot_ci = {}, {}, {}, {}, {}
    for m in ORDER:
        ss = sorted(acc_seed[m])
        a = np.array([acc_seed[m][s] for s in ss]); f = np.array([f1_seed[m][s] for s in ss])
        hs = 0 if m in DETERMINISTIC else _headline_seed(m)
        ph = preds[m][hs]
        out[m] = {"acc": float(a.mean()), "acc_std": float(a.std()),
                  "f1": float(f.mean()), "f1_std": float(f.std()),
                  "auc": float(auc_point.get(m, float("nan"))),
                  "group": GROUP[m], "deterministic": m in DETERMINISTIC,
                  "headline_seed": hs, "acc_per_seed": [round(v, 2) for v in a],
                  "f1_per_seed": [round(v, 4) for v in f]}
        out[m].update({k: v for k, v in extra.items() if k.startswith(m)})
        per_class[m] = classification_report(yte, ph, target_names=SUPER,
                                             output_dict=True, zero_division=0)
        confmats[m] = confusion_matrix(yte, ph).tolist()
        boot_ci[m] = _bootstrap_ci(yte, ph)
        # seed-averaged per-class for stochastic models (reviewer minor #13)
        if m in STOCHASTIC:
            accum = {c: {"precision": [], "recall": [], "f1-score": []} for c in SUPER}
            for s in preds[m]:
                rep = classification_report(yte, preds[m][s], target_names=SUPER,
                                            output_dict=True, zero_division=0)
                for c in SUPER:
                    for k in ("precision", "recall", "f1-score"):
                        accum[c][k].append(rep[c][k])
            per_class_avg[m] = {c: {k: [float(np.mean(v)), float(np.std(v))]
                                    for k, v in accum[c].items()} for c in SUPER}

    # McNemar on the fixed test set for the key comparisons (R1-M2)
    def P(m):
        return preds[m][0 if m in DETERMINISTIC else _headline_seed(m)]
    mcnemar = {
        "LogReg_vs_VQC": _mcnemar(yte, P("LogReg"), P("VQC")),
        "MLP55_vs_QCNN": _mcnemar(yte, P("MLP~55p"), P("QCNN")),
        "LogReg_vs_QSVM": _mcnemar(yte, P("LogReg"), P("QSVM")),
        "GradBoost_vs_VQC": _mcnemar(yte, P("GradBoost"), P("VQC")),
    }

    # ---------------------------------------------------------------------
    # Print summary table
    # ---------------------------------------------------------------------
    print("\n" + "=" * 92)
    print(f"CLEAN MATCHED-SUBSET RESULTS  (one fixed {subset}-record subset, fixed 600-record test)")
    print("-" * 92)
    print(f"{'Model':<12}{'Acc %':>9}{'SD':>6}{'95% CI':>16}{'Macro-F1':>11}{'AUC':>7}{'Group':>16}")
    for m in ORDER:
        r = out[m]
        det = " (det.)" if r["deterministic"] else ""
        ci = f"[{boot_ci[m][0]:.1f},{boot_ci[m][1]:.1f}]"
        auc = "  nan" if np.isnan(r['auc']) else f"{r['auc']:.3f}"
        print(f"{m:<12}{r['acc']:>9.1f}{r['acc_std']:>6.1f}{ci:>16}"
              f"{r['f1']:>11.3f}{auc:>8}   {GROUP[m] + det}")
    print("=" * 92)
    print(f"majority-class rate {maj:.1f}%  |  deterministic models fitted once (SD 0 by design)")
    print(f"tuned quantum configs: {qcfg}  |  QSVM support vectors: {extra.get('QSVM_support_vectors')}")
    print("\nMcNemar (fixed test set):")
    for k, v in mcnemar.items():
        print(f"  {k:<18} b={v['b_A_right_B_wrong']:>3} c={v['c_A_wrong_B_right']:>3}  p={v['p_value']:.2e}")

    # ---------------------------------------------------------------------
    # Write artefacts
    # ---------------------------------------------------------------------
    out["_meta"] = {"subset": subset, "seeds": seeds, "majority_rate": float(maj),
                    "quantum_config": {k: list(v) for k, v in qcfg.items()},
                    "tuning_grid": [list(g) for g in grid],
                    "per_class_headline": per_class, "per_class_seed_avg": per_class_avg,
                    "confusion": confmats, "bootstrap_ci95": boot_ci, "mcnemar": mcnemar,
                    "split_sizes": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
                    "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__,
                                 "pennylane": qml.__version__, "scipy": scipy.__version__}}
    with open(os.path.join(out_dir, "revision_results.json"), "w") as f:
        json.dump(out, f, indent=2)

    # per-seed supplementary table
    with open(os.path.join(out_dir, "per_seed_table.csv"), "w", newline="") as f:
        wri = csv.writer(f)
        wri.writerow(["model", "group", "deterministic"] +
                     [f"acc_seed{i}" for i in range(seeds)] + ["acc_mean", "acc_std",
                     "f1_mean", "f1_std", "ci95_lo", "ci95_hi"])
        for m in ORDER:
            r = out[m]
            row_acc = r["acc_per_seed"] + [""] * (seeds - len(r["acc_per_seed"]))
            wri.writerow([m, GROUP[m], r["deterministic"]] + row_acc +
                         [round(r["acc"], 2), round(r["acc_std"], 2),
                          round(r["f1"], 4), round(r["f1_std"], 4),
                          round(boot_ci[m][0], 2), round(boot_ci[m][1], 2)])

    # fixed-test predictions for every model (headline seed) for reviewer verification
    with open(os.path.join(out_dir, "test_predictions.csv"), "w", newline="") as f:
        wri = csv.writer(f)
        header = ["test_idx", "record_id", "y_true"] + ORDER
        wri.writerow(header)
        for k, ti in enumerate(idx_te):
            rid = str(rec_ids[ti]) if rec_ids is not None else ""
            row = [int(ti), rid, SUPER[yte[k]]]
            for m in ORDER:
                ph = preds[m][0 if m in DETERMINISTIC else _headline_seed(m)]
                row.append(SUPER[int(ph[k])])
            wri.writerow(row)

    try:                                 # run finished -> remove the resume checkpoint
        if os.path.exists(CKPT):
            os.remove(CKPT)
    except Exception:
        pass
    print(f"\nwrote: revision_results.json, per_seed_table.csv, test_predictions.csv, "
          f"split_record_ids.json  ->  {out_dir}")
    return out


if __name__ == "__main__":
    print("revision_fair_rerun (v3, fixed-split clean re-run) loaded. Call run({'feature_cache': ...}).")
