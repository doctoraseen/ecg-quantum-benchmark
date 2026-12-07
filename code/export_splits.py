"""
export_splits.py  --  write the exact record indices for each data split/seed.

Reproduces the identical stratified 3,000-record subset and 65/15/20 split used by
revision_fair_rerun.py and fix_tiny_mlp.py, and writes one CSV per split per seed,
so the exact composition of every partition is public and verifiable.

The feature cache stores arrays in the order the raw records were scanned; column
`row_index` is the position in that array. If you also keep the ordered list of
source record IDs (e.g. from q9_feature_fix), map row_index -> record ID to obtain
the record-level split. A `record_id` column is written when a `names`/`ids` array
is present in the cache.

USAGE
  import export_splits
  export_splits.run("features12_raw500.npz", subset=3000, seeds=3, outdir="splits")
"""

import os, csv
import numpy as np
from sklearn.model_selection import train_test_split


def _shared_split_indices(n, y, subset, seed):
    """Return (train_idx, val_idx, test_idx) as positions into the full array,
    matching the exact split used by the experiments."""
    all_idx = np.arange(n)
    sub_idx, _, ysub, _ = train_test_split(all_idx, y, train_size=subset, stratify=y, random_state=seed)
    tr, te, ytr, yte = train_test_split(sub_idx, ysub, test_size=0.20, stratify=ysub, random_state=seed)
    tr, va, ytr, yva = train_test_split(tr, ytr, test_size=0.1875, stratify=ytr, random_state=seed)
    return tr, va, te


def run(feature_cache, subset=3000, seeds=3, outdir="splits"):
    d = np.load(feature_cache, allow_pickle=True)
    y = d["y"].astype(int); n = len(y)
    ids = None
    for key in ("ids", "record_ids", "names"):
        if key in d and len(np.atleast_1d(d[key])) == n:
            ids = np.atleast_1d(d[key]); break
    os.makedirs(outdir, exist_ok=True)
    for seed in range(seeds):
        tr, va, te = _shared_split_indices(n, y, subset, seed)
        for part, idx in [("train", tr), ("val", va), ("test", te)]:
            path = os.path.join(outdir, f"split_seed{seed}_{part}.csv")
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                header = ["row_index", "label"] + (["record_id"] if ids is not None else [])
                w.writerow(header)
                for i in idx:
                    row = [int(i), int(y[i])] + ([str(ids[i])] if ids is not None else [])
                    w.writerow(row)
        print(f"seed {seed}: train {len(tr)}, val {len(va)}, test {len(te)} -> {outdir}/split_seed{seed}_*.csv")
    print("done. These indices reproduce the exact partitions used in all experiments.")


if __name__ == "__main__":
    print("export_splits loaded. Call run('features12_raw500.npz').")
