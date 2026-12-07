"""
q9_feature_fix.py  --  recompute the 12 engineered features from the RAW 500 Hz
records with a proper QRS detector, fixing the imprecise heart-rate feature.

Self-contained (no project imports). Reads the raw WFDBRecords, computes correct
rate/RR/spectral/morphology features, applies the same rhythm->super4 grouping,
and saves a feature cache (F, y) to Drive for use by Q1 (classical-on-features)
and Q3 (quantum ablation).

USAGE (Colab)
  !pip -q install wfdb scipy scikit-learn numpy
  import q9_feature_fix as q9
  q9.build_feature_cache(
      raw_root="/content/drive/MyDrive/Assen_june2026/a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0",
      out_cache="/content/drive/MyDrive/Assen_june2026/features12_raw500.npz")
"""

import os, glob
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import skew

FEATURE_NAMES = ["heart_rate", "rr_mean", "rr_std", "rr_cv", "rmssd",
                 "dom_freq", "spec_entropy", "amp_std", "amp_range",
                 "amp_absmax", "skew", "v1_ii_ratio"]
SUPER = ["AFIB", "GSVT", "SB", "SR"]

CHAPMAN_RHYTHM_MAP = {
    "426783006": "SR", "426177001": "SB", "427084000": "ST", "164889003": "AFIB",
    "164890007": "AF", "427393009": "SI", "426761007": "SVT", "713422000": "AT",
    "233896004": "AVNRT", "233897008": "AVRT", "195101003": "SAAWR"}
SUPER4 = {"AFIB": "AFIB", "AF": "AFIB", "SB": "SB", "SR": "SR", "SI": "SR",
          "ST": "GSVT", "SVT": "GSVT", "AT": "GSVT", "AVNRT": "GSVT",
          "AVRT": "GSVT", "SAAWR": "GSVT"}


# ---------------------------------------------------------------------------
# Proper QRS detection (Pan-Tompkins-style) at native sampling rate
# ---------------------------------------------------------------------------
def detect_rpeaks(sig, fs):
    ny = fs / 2.0
    b, a = butter(2, [5 / ny, min(15 / ny, 0.99)], btype="band")
    x = filtfilt(b, a, sig)
    # height from the 99th percentile (robust to a single artifact spike)
    h = 0.3 * np.percentile(x, 99)
    peaks, _ = find_peaks(x, distance=int(0.3 * fs), height=max(h, 1e-9),
                          prominence=0.3 * x.std())
    return peaks


def extract12_raw(sig12, fs, lead=1, v1=6):
    """sig12: (samples, 12) at native fs -> 12 features with a CORRECT heart rate."""
    L = sig12.shape[0]; dur = L / fs
    ii = sig12[:, lead].astype(np.float64)
    ii = (ii - ii.mean()) / (ii.std() + 1e-8)
    peaks = detect_rpeaks(ii, fs)
    hr = len(peaks) / dur * 60.0 if dur > 0 else 0.0
    if len(peaks) >= 2:
        rr = np.diff(peaks) / fs
        # physiological gate: keep RR in [0.25s (240bpm), 2.0s (30bpm)]
        rr = rr[(rr > 0.25) & (rr < 2.0)]
        if len(rr) >= 1:
            hr = 60.0 / rr.mean()             # rate from median-ish RR, robust
            rr_mean, rr_std = rr.mean(), rr.std()
            rr_cv = rr_std / (rr_mean + 1e-8)
            rmssd = np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else 0.0
        else:
            rr_mean = rr_std = rr_cv = rmssd = 0.0
    else:
        rr_mean = rr_std = rr_cv = rmssd = 0.0
    # spectral (rhythm band)
    freqs = np.fft.rfftfreq(L, 1.0 / fs); band = (freqs >= 0.5) & (freqs <= 5.0)
    mag = np.abs(np.fft.rfft(ii))
    if band.any():
        dom = freqs[band][np.argmax(mag[band])]
        p = mag[band] ** 2; p = p / (p.sum() + 1e-12)
        ent = float(-np.sum(p * np.log(p + 1e-12)))
    else:
        dom, ent = 0.0, 0.0
    v1sig = sig12[:, v1].astype(np.float64)
    feats = [hr, rr_mean, rr_std, rr_cv, rmssd, dom, ent,
             ii.std(), ii.max() - ii.min(), np.abs(ii).max(),
             float(skew(ii)), v1sig.std() / (ii.std() + 1e-8)]
    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
def build_feature_cache(raw_root, out_cache, min_class_count=30, verbose=True):
    import wfdb
    headers = sorted(glob.glob(os.path.join(raw_root, "WFDBRecords", "*", "*", "*.hea"))) \
        or sorted(glob.glob(os.path.join(raw_root, "*", "*", "*.hea")))
    if not headers:
        raise FileNotFoundError(f"No .hea under {raw_root}")
    if verbose:
        print(f"found {len(headers)} records; extracting corrected features...", flush=True)

    F, ylab, skipped = [], [], 0
    for hi, h in enumerate(headers):
        if verbose and hi % 5000 == 0:
            print(f"  {hi}/{len(headers)} kept {len(F)}", flush=True)
        rec = h[:-4]
        try:
            r = wfdb.rdrecord(rec)
        except Exception:
            skipped += 1; continue
        dx = next((c.split(":", 1)[1] for c in r.comments if c.strip().lower().startswith("dx")), None)
        if dx is None:
            skipped += 1; continue
        codes = [t.strip() for t in dx.replace(";", ",").split(",") if t.strip()]
        rhythm = next((CHAPMAN_RHYTHM_MAP[cc] for cc in codes if cc in CHAPMAN_RHYTHM_MAP), None)
        if rhythm is None:
            skipped += 1; continue
        sig = r.p_signal
        if sig is None or sig.shape[1] < 7:
            skipped += 1; continue
        F.append(extract12_raw(sig, float(r.fs)))
        ylab.append(SUPER.index(SUPER4[rhythm]))
    F = np.stack(F); y = np.array(ylab, dtype=np.int64)

    # drop rare classes
    counts = np.bincount(y, minlength=4)
    keep = np.isin(y, [k for k in range(4) if counts[k] >= min_class_count])
    F, y = F[keep], y[keep]

    if verbose:
        print(f"\nextracted {len(y)} records, {skipped} skipped")
        print(f"class counts: {dict(zip(SUPER, np.bincount(y, minlength=4).tolist()))}")
        print("\n--- SANITY: mean heart-rate feature per class (should be physiological) ---")
        hr = FEATURE_NAMES.index("heart_rate")
        for k, cls in enumerate(SUPER):
            v = F[y == k, hr]
            print(f"  {cls:<5} HR = {v.mean():6.1f} bpm  (median {np.median(v):6.1f}, "
                  f"5-95%: {np.percentile(v,5):.0f}-{np.percentile(v,95):.0f})")
        print("Expected: SB < 60, SR ~ 60-100, GSVT elevated, AFIB variable/high.")

    np.savez(out_cache, F=F, y=y, feature_names=np.array(FEATURE_NAMES, dtype=object))
    if verbose:
        print(f"\nsaved feature cache -> {out_cache}")
    return F, y


if __name__ == "__main__":
    print("q9_feature_fix loaded. Call build_feature_cache(raw_root, out_cache).")
