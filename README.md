# Compact Models for 12-Lead ECG Rhythm Classification: An Accuracy–Parameter Benchmark of Feature-Based Classical and Quantum Approaches

Code and results for a representation-controlled accuracy–parameter benchmark of
four-class 12-lead ECG rhythm classification (AFIB, GSVT, SB, SR). Every
feature-based model — classical, variational-quantum, and quantum-kernel — is
trained on the **same engineered features, the same fixed data split, and the same
protocol**, so differences reflect the model, not the input representation.

**Authors:** Aseenababu Shaik, K. Bhasker Reddy
(Department of Computer Science and Engineering, Koneru Lakshmaiah Education
Foundation, Vijayawada, India)

**Paper:** *(add journal / DOI once published)*
**Archived release:** *(add Zenodo DOI)*

---

## Key result

At a matched 52-parameter budget on identical data, a classical logistic
regression (87.3%) exceeds a variational quantum circuit (73.3%) by 14 accuracy
points (McNemar p = 1.9 × 10⁻¹⁸), and a convex quantum-kernel SVM (73.0%) trails
it by 14.3 points. The apparent "parameter efficiency" of the shallow circuits is
explained by the compact feature representation, not a quantum property.

| Model | Params | Acc % (mean ± SD, 5 seeds) | Macro-F1 | AUC |
|---|---|---|---|---|
| Random forest | ~923k | 91.8 ± 0.1 | 0.913 | 0.985 |
| Gradient boosting | ~1,500 | 91.3 ± 0.0 | 0.906 | 0.980 |
| Logistic regression | 52 | 87.3 ± 0.0 | 0.867 | 0.952 |
| Linear SVM | 52 | 87.0 ± 0.0 | 0.862 | 0.950 |
| Heart-rate rule | 15 | 73.5 ± 0.0 | 0.660 | 0.888 |
| **VQC** | 52 | 73.3 ± 1.3 | 0.706 | 0.905 |
| **Quantum-kernel SVM** | — | 73.0 ± 0.0 | 0.722 | — |
| **QCNN** | 24 | 43.4 ± 0.8 | 0.409 | 0.756 |

Deterministic models are fitted once on the fixed split, so their seed SD is zero
by construction. Full numbers, per-class results, confusion matrices, bootstrap
CIs and McNemar tests are in `results/clean_results_v3c.json`.

---

## Data

PhysioNet **ECG-Arrhythmia (Chapman-Shaoxing)** database, v1.0.0:
https://physionet.org/content/ecg-arrhythmia/1.0.0/ (open access; cite Zheng et
al., *Sci. Rep.* 2020, and Goldberger et al., *Circulation* 2000). The database is
not redistributed here. Download it from PhysioNet and point the scripts at the
local `WFDBRecords` folder. 44,204 records are retained after grouping to four
rhythm classes; the database provides one recording per subject, so record-level
splitting is patient-level splitting.

---

## Environment

Tested versions (from the run manifest):

```
Python 3.13 · numpy 2.4.6 · scikit-learn 1.6.1 · scipy 1.16.3 · pennylane 0.45.1
```

Install:

```bash
pip install -r requirements.txt
```

PyTorch is optional and only used to measure the reference CNN/LSTM edge cost.

---

## Reproduce

Scripts are written to run on Google Colab (CPU runtime is sufficient; the
quantum models are simulated on PennyLane `default.qubit` and get no benefit from
a GPU). Set a results directory once and pass it to each step.

1. **Features** — extract the 12 engineered features from the raw records:
   `code/q9_feature_fix.py` → writes `features12_raw500.npz`.
2. **Accuracy benchmark** — `code/revision_fair_rerun.py` (import and call
   `run({...})`). One fixed 3,000-record subset, a fixed 600-record test set, and
   five seeds that vary only stochastic initialisation. Writes
   `revision_results.json`, `per_seed_table.csv`, `test_predictions.csv`,
   `split_record_ids.json`. Quantum circuits are in `code/q3_quantum_rerun.py`.
3. **Edge cost** — `code/edge_cost_measure.py`: serialized model size and
   single-record CPU latency (median of 500 timed predictions after 20 warm-up),
   with the feature front end timed separately. Writes `edge_cost_results.json`.
4. **Figures** — `code/make_figs.py` (accuracy–parameter frontier and confusion
   matrices) and `code/draw_circuits.py` (VQC/QCNN circuit diagrams).
5. **Split export** — `code/export_splits.py` writes the per-record split IDs for
   independent reproduction.

Colab convenience wrappers are in `colab/` (`run_clean.py` runs the full accuracy
benchmark and prints a summary; `find_results.py` locates the output files).

> Note: the exact split record IDs and per-seed tables produced by a run belong in
> `results/`. Add `split_record_ids.json`, `per_seed_table.csv`,
> `test_predictions.csv`, and `edge_cost_results.json` from your run folder before
> archiving.

---

## Research integrity

All reported numbers were produced by the authors' own runs on the stated data; no
values are invented. Random seeds are fixed, and the feature standardiser and PCA
are fitted on the training split only. A generative AI assistant was used to help
develop and debug the code and draft the manuscript; all code was executed,
inspected, and validated by the authors, who take full responsibility.

## License

MIT — see `LICENSE`.
