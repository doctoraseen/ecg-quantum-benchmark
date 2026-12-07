"""
find_results.py  --  locate and summarise the clean-run artefacts in Colab.

Searches the mounted Google Drive AND the local Colab session for the four files
written by revision_fair_rerun.run(), prints where each one is (with timestamp),
then loads revision_results.json and prints a compact summary you can paste back.

Runtime: CPU (file search only; no GPU, no High-RAM).

USAGE (Colab) -- just run this one cell:
"""

import os, glob, json, time

# 1) make sure Drive is mounted (ignore if already mounted)
try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except Exception as e:
    print("(not in Colab or Drive already handled):", e)

TARGETS = ["revision_results.json", "per_seed_table.csv",
           "test_predictions.csv", "split_record_ids.json"]
# search roots: whole Drive + the local session
ROOTS = ["/content/drive/MyDrive", "/content"]

print("searching for clean-run artefacts...\n")
found = {}
for name in TARGETS:
    hits = []
    for root in ROOTS:
        hits += glob.glob(os.path.join(root, "**", name), recursive=True)
    hits = sorted(set(hits), key=lambda p: os.path.getmtime(p), reverse=True)
    found[name] = hits
    if hits:
        for p in hits:
            ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
            print(f"  FOUND  {name:24} {ts}  {p}")
    else:
        print(f"  MISSING {name:24} (not found under {ROOTS})")

# 2) load and summarise the main results file (newest copy)
rj = found["revision_results.json"]
if not rj:
    print("\nrevision_results.json was not found. Either the run did not finish, "
          "or out_dir pointed elsewhere. Re-run rev.run(...) and note the final "
          "'wrote: ... -> <path>' line it prints, then re-run this cell.")
else:
    path = rj[0]
    print(f"\n{'='*70}\nSUMMARY of {path}\n{'='*70}")
    with open(path) as f:
        R = json.load(f)
    meta = R.get("_meta", {})
    order = ["HR-rule","LogReg","LinearSVM","MLP~55p","MLP~38p","GradBoost",
             "RandForest","VQC","QCNN","QSVM"]
    ci = meta.get("bootstrap_ci95", {})
    print(f"{'Model':<12}{'Acc%':>8}{'SD':>6}{'95% CI':>16}{'MacroF1':>10}{'AUC':>8}  per-seed")
    for m in order:
        if m not in R:
            continue
        r = R[m]
        c = ci.get(m, [float('nan'),float('nan')])
        auc = r.get('auc', float('nan'))
        print(f"{m:<12}{r['acc']:>8.1f}{r['acc_std']:>6.1f}"
              f"{'['+format(c[0],'.1f')+','+format(c[1],'.1f')+']':>16}"
              f"{r['f1']:>10.3f}{auc:>8.3f}  {r.get('acc_per_seed')}")
    print("-"*70)
    print("subset:", meta.get("subset"), "| seeds:", meta.get("seeds"),
          "| majority rate:", round(meta.get("majority_rate", float('nan')),1), "%")
    print("quantum config:", meta.get("quantum_config"),
          "| tuning grid:", meta.get("tuning_grid"))
    print("QSVM support vectors:", R.get("QSVM", {}).get("QSVM_support_vectors"))
    print("versions:", meta.get("versions"))
    print("\nMcNemar (fixed test set):")
    for k, v in meta.get("mcnemar", {}).items():
        print(f"  {k:<18} b={v['b_A_right_B_wrong']:>3} c={v['c_A_wrong_B_right']:>3}  p={v['p_value']:.2e}")
    print("\nConfusion matrices (headline seed), rows=true [AFIB,GSVT,SB,SR]:")
    for m, cm in meta.get("confusion", {}).items():
        print(f"  {m}: {cm}")
    print("\n>>> Copy everything from 'SUMMARY' down and paste it back to continue Q1 + Q8. <<<")
