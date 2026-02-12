import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
import tensorflow as tf

AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "Q": "Q", "/": "Q", "f": "Q", "p": "Q", "t": "Q", "u": "Q", "?": "Q",
    "|": "Q", "[": "Q", "]": "Q", "!": "Q", "x": "Q"
}
AAMI_TO_ID = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}
ID_TO_AAMI = {v: k for k, v in AAMI_TO_ID.items()}

def robust_normalize(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-8
    x = (x - med) / mad
    x = np.clip(x, -10, 10)
    return x

def read_records_file(data_raw: Path):
    records_path = data_raw / "RECORDS"
    if not records_path.exists():
        raise FileNotFoundError(f"RECORDS file not found at: {records_path}")
    lines = records_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    records = [ln.strip() for ln in lines if ln.strip()]
    return records

def load_record(data_raw: Path, rec_name: str):
    rec_path = (data_raw / rec_name).as_posix()
    record = wfdb.rdrecord(rec_path)
    ann = wfdb.rdann(rec_path, "atr")
    return record, ann

def choose_lead(sig):
    if sig.ndim == 1:
        return sig
    return sig[:, 0]

def segment_beats(record, ann, window_sec=1.2, target_fs=360, max_beats=2000):
    fs = int(record.fs)
    if fs != target_fs:
        return None, None

    sig = choose_lead(record.p_signal.astype(np.float32))
    sig = robust_normalize(sig)

    half_win = int((window_sec * target_fs) / 2)

    X = []
    meta = []
    count = 0

    for s, sym in zip(ann.sample, ann.symbol):
        aami = AAMI_MAP.get(sym, None)
        if aami is None:
            continue

        start = s - half_win
        end = s + half_win
        if start < 0 or end > len(sig):
            continue

        seg = sig[start:end].copy()
        if len(seg) != 2 * half_win:
            continue

        X.append(seg)
        meta.append({"sample": int(s), "symbol": sym, "aami_true": aami})
        count += 1
        if count >= max_beats:
            break

    if not X:
        return None, None

    X = np.stack(X, axis=0)[..., np.newaxis].astype(np.float32)
    return X, pd.DataFrame(meta)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_raw", type=str, default="data_raw", help="Folder containing RECORDS + ECG files")
    ap.add_argument("--model", type=str, default="results/ecg_aami_cnn.keras", help="Path to trained .keras model")
    ap.add_argument("--out", type=str, default="results/predictions.csv", help="Output CSV path")
    ap.add_argument("--window_sec", type=float, default=1.2)
    ap.add_argument("--max_beats", type=int, default=2000)
    args = ap.parse_args()

    data_raw = Path(args.data_raw)
    model_path = Path(args.model)

    model = tf.keras.models.load_model(model_path)

    records = read_records_file(data_raw)

    all_rows = []

    for rec in records:
        try:
            record, ann = load_record(data_raw, rec)
        except Exception as e:
            print(f"[WARN] Skip {rec}: {e}")
            continue

        X, meta = segment_beats(record, ann, window_sec=args.window_sec, max_beats=args.max_beats)
        if X is None:
            print(f"[WARN] No beats usable in {rec}")
            continue

        prob = model.predict(X, verbose=0)
        pred = np.argmax(prob, axis=1)

        meta["record"] = rec
        meta["pred_class"] = [ID_TO_AAMI[int(p)] for p in pred]
        meta["confidence"] = np.max(prob, axis=1)

        # Add per-class probabilities (clinical vibe)
        for i, lab in ID_TO_AAMI.items():
            meta[f"p_{lab}"] = prob[:, i]

        all_rows.append(meta)

    if not all_rows:
        print("[ERROR] No predictions produced. Check data_raw / RECORDS / files.")
        return

    df = pd.concat(all_rows, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"[DONE] Wrote predictions: {out_path}")
    print(df.head(10).to_string(index=False))

if __name__ == "__main__":
    main()