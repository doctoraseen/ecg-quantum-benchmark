# ============================================================================
#  BSPC clean re-run -- PASTE THIS WHOLE THING AS ONE COLAB CELL.
#  It loads the scripts from DRIVE (not /content), so a disconnect never loses
#  them, and resumes from the per-seed checkpoint. After any disconnect, just
#  RE-RUN this same cell -- it continues where it stopped.
#
#  ONE-TIME SETUP (do this in the Google Drive website, drive.google.com, NOT in
#  Colab -- files put in Colab's /content are wiped on every disconnect):
#    Put these two files in the folder  MyDrive/Assen_june2026/code/ :
#       revision_fair_rerun.py   (version clean-v3c)
#       q3_quantum_rerun.py      (version bcast-v3c)
#  (If the folder has older copies, replace them with these.)
# ============================================================================
import os, sys, glob, importlib

os.system("pip -q install pennylane scikit-learn numpy scipy wfdb >/dev/null 2>&1")

from google.colab import drive
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")

CODE = "/content/drive/MyDrive/Assen_june2026/code"
sys.path.insert(0, CODE)

# fresh import straight from Drive (drop any cached/stale modules first)
for m in ("q3_quantum_rerun", "revision_fair_rerun"):
    sys.modules.pop(m, None)
try:
    import q3_quantum_rerun, revision_fair_rerun as rev
    importlib.reload(q3_quantum_rerun); importlib.reload(rev)
except ModuleNotFoundError as e:
    raise SystemExit(f"STOP: {e}. Put revision_fair_rerun.py and q3_quantum_rerun.py in {CODE} "
                     f"via the Google Drive website, then re-run this cell.")

qv = getattr(q3_quantum_rerun, "__version__", None)
rv = getattr(rev, "__version__", None)
print(f"loaded: revision_fair_rerun={rv} from {rev.__file__}; q3={qv}")
assert rv == "clean-v3c", f"STOP: revision_fair_rerun is '{rv}', need 'clean-v3c' -- replace it in {CODE}."
assert qv == "bcast-v3c", f"STOP: q3_quantum_rerun is '{qv}', need 'bcast-v3c' -- replace it in {CODE}."

cands = glob.glob("/content/drive/MyDrive/**/features12_raw500.npz", recursive=True)
if not cands:
    raise SystemExit("STOP: features12_raw500.npz not found anywhere in Drive.")
cache = sorted(cands, key=os.path.getmtime)[-1]
out_dir = "/content/drive/MyDrive/Assen_june2026/results"
os.makedirs(out_dir, exist_ok=True)
print("feature cache:", cache, "\nout_dir:", out_dir, "\n")

out = rev.run({"feature_cache": cache, "subset": 3000, "seeds": 5, "out_dir": out_dir})

# ---- paste-able summary ----
meta = out.get("_meta", {}); ci = meta.get("bootstrap_ci95", {})
order = ["HR-rule","LogReg","LinearSVM","MLP~55p","MLP~38p","GradBoost",
         "RandForest","VQC","QCNN","QSVM"]
print("\n" + "="*78 + "\nSUMMARY (paste everything below this line)\n" + "="*78)
print(f"{'Model':<12}{'Acc%':>7}{'SD':>6}{'95%CI':>15}{'MacroF1':>9}{'AUC':>7}  per-seed-acc")
for m in order:
    if m not in out: continue
    r = out[m]; c = ci.get(m, [float('nan'), float('nan')])
    print(f"{m:<12}{r['acc']:>7.1f}{r['acc_std']:>6.1f}"
          f"{'['+format(c[0],'.1f')+','+format(c[1],'.1f')+']':>15}"
          f"{r['f1']:>9.3f}{r.get('auc', float('nan')):>7.3f}  {r.get('acc_per_seed')}")
print(f"subset {meta.get('subset')} | seeds {meta.get('seeds')} | "
      f"majority {round(meta.get('majority_rate', float('nan')),1)}% | "
      f"quantum_cfg {meta.get('quantum_config')} | QSVM SVs {out.get('QSVM',{}).get('QSVM_support_vectors')}")
print("versions:", meta.get("versions"))
print("McNemar:", {k: (v['b_A_right_B_wrong'], v['c_A_wrong_B_right'], round(v['p_value'], 6))
                   for k, v in meta.get("mcnemar", {}).items()})
print("confusion (rows true [AFIB,GSVT,SB,SR]):")
for m, cm in meta.get("confusion", {}).items():
    print(f"  {m}: {cm}")
import json as _json
print("per_class_headline:", _json.dumps(meta.get("per_class_headline", {}))[:3500])
print("="*78)
