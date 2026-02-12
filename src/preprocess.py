import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import wfdb

# ----------------------------
# AAMI mapping (MIT-BIH -> AAMI)
# ----------------------------
AAMI_MAP = {
    # N class (Normal + bundle branch blocks)
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    # S class (Supraventricular ectopic)
    "A": "S", "a": "S", "J": "S", "S": "S",
    # V class (Ventricular ectopic)
    "V": "V", "E": "V",
    # F class (Fusion)
    "F": "F",
    # Q class (Unknown/others)
    "Q": "Q", "/": "Q", "f": "Q", "p": "Q", "t": "Q", "u": "Q", "?": "Q",
    # Some datasets contain these:
    "|": "Q", "[": "Q", "]": "Q", "!": "Q", "x": "Q"
}

AAMI_TO_ID = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}
ID_TO_AAMI = {v: k for k, v in AAMI_TO_ID.items()}

def read_records_file(data_raw: Path):
    records_path = data_raw / "RECORDS"
    if not records_path.exists():
        raise FileNotFoundError(f"RECORDS file not found at: {records_path}")
    lines = records_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    # RECORDS often contains "100" or "mitdb/100"
    records = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        # Keep as-is; wfdb can read relative paths from data_raw if we pass full path
        records.append(ln)
    return records

def load_record(data_raw: Path, rec_name: str):
    # If RECORDS has "mitdb/100", join and strip extension
    rec_path = (data_raw / rec_name).as_posix()
    # wfdb reads by base name; no extension
    record = wfdb.rdrecord(rec_path)
    ann = wfdb.rdann(rec_path, "atr")
    return record, ann

def choose_lead(sig, record):
    """
    Choose a single channel (lead) consistently.
    If 2 leads exist, we pick the first by default.
    """
    if sig.ndim == 1:
        return sig
    return sig[:, 0]

def robust_normalize(x):
    # robust scaling using median / IQR-ish (avoid outliers)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-8
    x = (x - med) / mad
    # clamp extreme values
    x = np.clip(x, -10, 10)
    return x

def build_dataset(
    data_raw: Path,
    out_dir: Path,
    window_sec: float = 1.2,
    target_fs: int = 360,
    max_beats_per_record: int = 5000,
    keep_classes=("N", "S", "V", "F", "Q")
):
    out_dir.mkdir(parents=True, exist_ok=True)

    records = read_records_file(data_raw)

    X_list = []
    y_list = []
    meta_rows = []

    for rec in tqdm(records, desc="Processing records"):
        try:
            record, ann = load_record(data_raw, rec)
        except Exception as e:
            print(f"[WARN] Skipping record {rec}: {e}")
            continue

        fs = int(record.fs)
        sig = record.p_signal.astype(np.float32)
        sig = choose_lead(sig, record)
        sig = robust_normalize(sig)

        # Beat sample indices and symbols
        beat_samples = ann.sample
        beat_symbols = ann.symbol

        # window: centered around beat
        half_win = int((window_sec * target_fs) / 2)

        # Resample factor if needed (most MIT-BIH is 360Hz already)
        # We'll only support 360Hz directly for simplicity/reliability.
        if fs != target_fs:
            print(f"[WARN] {rec}: fs={fs} != {target_fs}. Skipping for simplicity.")
            continue

        count = 0
        for s, sym in zip(beat_samples, beat_symbols):
            aami = AAMI_MAP.get(sym, None)
            if aami is None:
                continue
            if aami not in keep_classes:
                continue

            start = s - half_win
            end = s + half_win

            if start < 0 or end > len(sig):
                continue

            segment = sig[start:end].copy()
            if len(segment) != 2 * half_win:
                continue

            X_list.append(segment)
            y_list.append(AAMI_TO_ID[aami])
            meta_rows.append({"record": rec, "sample": int(s), "symbol": sym, "aami": aami})

            count += 1
            if count >= max_beats_per_record:
                break

    X = np.stack(X_list, axis=0)  # (N, T)
    y = np.array(y_list, dtype=np.int64)

    # Add channel dim for 1D CNN: (N, T, 1)
    X = X[..., np.newaxis].astype(np.float32)

    meta = pd.DataFrame(meta_rows)

    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "y.npy", y)
    meta.to_csv(out_dir / "meta.csv", index=False)

    # summary
    counts = pd.Series(y).map(ID_TO_AAMI).value_counts().sort_index()
    summary = "\n".join([f"{k}: {v}" for k, v in counts.items()])
    (out_dir / "class_distribution.txt").write_text(summary, encoding="utf-8")

    print(f"\n[DONE] Saved:")
    print(f"  {out_dir / 'X.npy'}  shape={X.shape}")
    print(f"  {out_dir / 'y.npy'}  shape={y.shape}")
    print(f"  {out_dir / 'meta.csv'} rows={len(meta)}")
    print(f"  {out_dir / 'class_distribution.txt'}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_raw", type=str, default="data_raw", help="Path to raw MIT-BIH folder with RECORDS")
    ap.add_argument("--out", type=str, default="data_processed", help="Output folder for X/y/meta")
    ap.add_argument("--window_sec", type=float, default=1.2, help="Beat window length in seconds")
    ap.add_argument("--max_beats_per_record", type=int, default=5000, help="Cap beats per record")
    args = ap.parse_args()

    data_raw = Path(args.data_raw)
    out_dir = Path(args.out)

    build_dataset(
        data_raw=data_raw,
        out_dir=out_dir,
        window_sec=args.window_sec,
        max_beats_per_record=args.max_beats_per_record
    )

if __name__ == "__main__":
    main()