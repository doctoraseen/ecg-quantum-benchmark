# Compact Models for 12-Lead ECG Rhythm Classification: An Accuracy–Parameter Benchmark of Feature-Based Classical and Quantum Approaches

Code and results for the four-class (AFIB, GSVT, SB, SR) rhythm-classification
benchmark on the PhysioNet *ecg-arrhythmia* database (v1.0.0; 44,204 records).
Every feature-based model shares the same twelve engineered features and the
same stratified five-fold cross-validation; shallow quantum circuits are
compared against classical models at matched parameter budget and matched input
representation.

## Dataset
PhysioNet *A large scale 12-lead electrocardiogram database for arrhythmia study*
(v1.0.0), DOI 10.13026/wgex-er52. Not redistributed here — download from
PhysioNet. The four-class grouping is re-derived from `ConditionNames_SNOMED-CT.csv`
and reproduces the published class counts (AFIB 9,772; GSVT 8,156; SB 16,539;
SR 9,737).

## Layout
```
code/
  cv_rerun.py          5-fold CV: classical, VQC, QCNN, quantum-kernel SVM,
                       PCA-matched controls, pooled-OOF exact-binomial McNemar,
                       plus run_full_data() for full-data LogReg / gradient boosting
  cnn_lstm_rerun.py    raw-waveform CNN and BiLSTM reference models (seeds,
                       logged split, bootstrap CIs, edge cost)
  edge_cost_measure.py serialized size + single-record CPU latency
results/
  cv_results.json          per-model mean/SD/CI, AUC, per-class, pooled confusion,
                           McNemar, tuned configs
  cv_per_fold_seed.csv     every per-fold, per-seed accuracy / macro-F1
  cv_oof_predictions.csv   per-record out-of-fold prediction for every model
  dl_results.json          CNN / LSTM accuracy, CIs, parameters, edge cost
  dl_split_ids.json        CNN / LSTM train/val/test record ids  (add from your run)
```

## Reproduce
```bash
pip install -r requirements.txt
```
```python
import cv_rerun as cv
cv.run({"feature_cache": "features12_raw500.npz", "subset": 3000,
        "folds": 5, "seeds": 5, "seeds_quantum": 3, "out_dir": "results"})
cv.run_full_data({"feature_cache": "features12_raw500.npz", "folds": 5, "out_dir": "results"})

import cnn_lstm_rerun as cl
cl.build_cache(raw_root="ecg-arrhythmia-1.0.0", out_npz="raw12_len1000.npz",
               condition_csv="ecg-arrhythmia-1.0.0/ConditionNames_SNOMED-CT.csv")
cl.run(cache="raw12_len1000.npz", out_dir="results", seeds=3)   # GPU
```

## Environment of record
numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1, PennyLane 0.45.1, PyTorch 2.14.1,
Python 3.13. Edge latency measured on an AMD EPYC 7B12 CPU (single process,
batch size 1). Quantum circuits are simulated on PennyLane's state-vector
backend and are not hardware-representative.

## Headline results (5-fold CV)
| Model | Params | Accuracy |
|---|---|---|
| Gradient boosting | ~1.5k | 91.4 ± 1.2% |
| Logistic regression | 52 | 87.2 ± 0.9% |
| RBF-SVM on 6-dim PCA | kernel | 81.7 ± 0.9% |
| Variational quantum circuit | 52 | 78.2 ± 0.6% |
| Quantum-kernel SVM | kernel | 77.7 ± 0.9% |
| Quantum convolutional network | 24 | 57.1 ± 5.8% |

At matched parameters and matched input, compact classical models match or beat
the quantum circuits; the quantum gap against the full-feature models is largely
the PCA/qubit dimensionality bottleneck, not a quantum property.

## Citation
Shaik, A., Bhasker Reddy, K. *Compact Models for 12-Lead ECG Rhythm
Classification: An Accuracy–Parameter Benchmark of Feature-Based Classical and
Quantum Approaches.* (under review).

AI-use disclosure: a large language model assisted with code development and
manuscript drafting; all code was executed and validated by the authors and
every reported number comes from the authors' own runs.
