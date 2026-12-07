"""
run_clean.py  --  one-shot runner for the BSPC CLEAN re-run (v3), with a VERSION
GUARD so a stale copy of revision_fair_rerun.py can never run by mistake.

Runtime: CPU, High-RAM OFF. (default.qubit simulation gets no GPU benefit.)
Expect ~20-40 min; the VQC/QCNN 5-seed training and the quantum kernel dominate.

It: installs deps, mounts Drive, makes sure both scripts are present, REFUSES to
run unless revision_fair_rerun.__version__ == 'clean-v3', runs the re-run writing
results to Drive, then prints a paste-able summary. One cell does everything.

BEFORE RUNNING: upload the v3 scripts once (they auto-recover from Drive after that):
    revision_fair_rerun.py   (must be the v3 I sent -- has __version__ = 'clean-v3')
    q3_quantum_rerun.py
Feature cache must be in Drive: features12_raw500.npz
"""
import os, glob, sys, shutil

REQUIRED_VERSION = "clean-v3c"
CODE_DIR = "/content/drive/MyDrive/Assen_june2026/code"
# known stale location that caused an old script to run before:
STALE_PATHS = ["/content/drive/MyDrive/Assen_june2026/revision_fair_rerun.py"]

# ---- 1. deps ----
os.system("pip -q install pennylane scikit-learn numpy scipy wfdb >/dev/null 2>&1")

# ---- 2. Drive ----
try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except Exception as e:
    print("Drive mount note:", e)

# ---- 3. ensure scripts in session; recover ONLY from the canonical code/ dir ----
#         (never a blind Drive-wide glob -- that is what pulled the stale copy)
for m in ("revision_fair_rerun.py", "q3_quantum_rerun.py"):
    if not os.path.exists(f"/content/{m}"):
        src = os.path.join(CODE_DIR, m)
        if os.path.exists(src):
            shutil.copy(src, f"/content/{m}")
            print(f"recovered {m} from {src}")
missing = [m for m in ("revision_fair_rerun.py", "q3_quantum_rerun.py")
           if not os.path.exists(f"/content/{m}")]
if missing:
    sys.exit(f"STOP: upload these with files.upload(): {missing}")

# ---- 4. feature cache ----
cands = glob.glob("/content/drive/MyDrive/**/features12_raw500.npz", recursive=True)
if not cands:
    sys.exit("STOP: features12_raw500.npz not found in Drive. Build it first.")
cache = sorted(cands, key=os.path.getmtime, reverse=True)[0]
import numpy as np
d = np.load(cache, allow_pickle=True)
print("feature cache:", cache)
print("cache keys:", d.files, "| F:", d["F"].shape, "| classes:", np.bincount(d["y"]).tolist())

# ---- 5. fresh import + VERSION GUARD (the fix) ----
for mod in ("revision_fair_rerun", "q3_quantum_rerun"):
    sys.modules.pop(mod, None)            # drop any cached (possibly stale) module
sys.path.insert(0, "/content")
import q3_quantum_rerun, revision_fair_rerun as rev
ver = getattr(rev, "__version__", None)
print(f"loaded revision_fair_rerun from: {rev.__file__}  (version={ver})")
if ver != REQUIRED_VERSION:
    for p in [f"/content/revision_fair_rerun.py"] + STALE_PATHS + \
             [os.path.join(CODE_DIR, "revision_fair_rerun.py")]:
        try:
            if os.path.exists(p):
                os.remove(p); print("removed stale copy:", p)
        except Exception as e:
            print("(could not remove", p, ":", e, ")")
    sys.exit(f"STOP: loaded script is version '{ver}', need '{REQUIRED_VERSION}'. "
             f"Stale copies were deleted. Upload the v3 revision_fair_rerun.py with "
             f"files.upload() and re-run this cell.")

# ---- 6. version OK -> back up verified v3, purge the stale Drive copy ----
try:
    os.makedirs(CODE_DIR, exist_ok=True)
    for m in ("revision_fair_rerun.py", "q3_quantum_rerun.py"):
        shutil.copy(f"/content/{m}", os.path.join(CODE_DIR, m))
    for p in STALE_PATHS:
        if os.path.exists(p):
            os.remove(p); print("removed stale Drive copy:", p)
    print("backed up verified v3 to", CODE_DIR)
except Exception as e:
    print("(backup skipped:", e, ")")

# ---- 7. run (writes artefacts to Drive) ----
out_dir = os.path.join(os.path.dirname(cache), "results")
os.makedirs(out_dir, exist_ok=True)
print("out_dir:", out_dir)
print("\nstarting clean re-run (this takes a while)...\n", flush=True)
out = rev.run({"feature_cache": cache, "subset": 3000, "seeds": 5, "out_dir": out_dir})

# ---- 8. confirm artefacts ----
print("\n--- artefacts written ---")
for fn in ["revision_results.json", "per_seed_table.csv",
           "test_predictions.csv", "split_record_ids.json"]:
    p = os.path.join(out_dir, fn)
    print(("OK   " if os.path.exists(p) else "MISS ") + p +
          (f"  ({os.path.getsize(p)} B)" if os.path.exists(p) else ""))

# ---- 9. paste-able summary (copy from the SUMMARY line down) ----
meta = out.get("_meta", {})
order = ["HR-rule","LogReg","LinearSVM","MLP~55p","MLP~38p","GradBoost",
         "RandForest","VQC","QCNN","QSVM"]
ci = meta.get("bootstrap_ci95", {})
print("\n" + "="*78 + "\nSUMMARY (paste everything below this line)\n" + "="*78)
print(f"{'Model':<12}{'Acc%':>7}{'SD':>6}{'95%CI':>15}{'MacroF1':>9}{'AUC':>7}  per-seed-acc")
for m in order:
    if m not in out:
        continue
    r = out[m]; c = ci.get(m, [float('nan'), float('nan')])
    print(f"{m:<12}{r['acc']:>7.1f}{r['acc_std']:>6.1f}"
          f"{'['+format(c[0],'.1f')+','+format(c[1],'.1f')+']':>15}"
          f"{r['f1']:>9.3f}{r.get('auc', float('nan')):>7.3f}  {r.get('acc_per_seed')}")
print(f"subset {meta.get('subset')} | seeds {meta.get('seeds')} | "
      f"majority {round(meta.get('majority_rate', float('nan')),1)}% | "
      f"quantum_cfg {meta.get('quantum_config')} | QSVM SVs {out.get('QSVM',{}).get('QSVM_support_vectors')}")
print("versions:", meta.get("versions"))
print("McNemar:", {k: (v['b_A_right_B_wrong'], v['c_A_wrong_B_right'], round(v['p_value'],6))
                   for k, v in meta.get("mcnemar", {}).items()})
print("confusion (rows true [AFIB,GSVT,SB,SR]):")
for m, cm in meta.get("confusion", {}).items():
    print(f"  {m}: {cm}")
print("per_class_headline:")
import json as _json
print(_json.dumps(meta.get("per_class_headline", {}), indent=0)[:4000])
print("="*78)
