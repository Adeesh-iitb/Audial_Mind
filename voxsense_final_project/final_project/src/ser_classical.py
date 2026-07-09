"""
Milestone 1 — Week 2: Classical SER pipeline
=============================================
Extract MFCC + eGeMAPS (88-dim) features for the RAVDESS dataset, train an
RBF-kernel SVM with 10-fold cross-validation, and report UAR (Unweighted
Average Recall) — the field-standard metric for (class-balanced) SER.

RAVDESS filename convention:
    03-01-06-01-02-01-12.wav
     |  |  |  |  |  |  |
     |  |  |  |  |  |  +-- Actor ID (odd=male, even=female)
     |  |  |  |  |  +----- Repetition (1st/2nd)
     |  |  |  |  +-------- Statement ("Kids are talking..." / "Dogs are sitting...")
     |  |  |  +----------- Emotional intensity (01=normal, 02=strong)
     |  |  +-------------- Emotion (01..08)
     |  +----------------- Vocal channel (01=speech, 02=song)
     +-------------------- Modality (01=full-AV, 02=video-only, 03=audio-only)

Usage:
    python src/ser_classical.py --data_dir path/to/RAVDESS --out_model models/svm_egemaps.joblib
"""
import argparse
import glob
import os

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocessing import load_and_preprocess, TARGET_SR

EMOTION_MAP = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}


def parse_label(filename: str) -> str:
    code = os.path.basename(filename).split("-")[2]
    return EMOTION_MAP[code]


def extract_mfcc(audio: np.ndarray, sr: int, n_mfcc: int = 13) -> np.ndarray:
    """MFCC + delta + delta-delta, mean+std pooled over time -> fixed-length vector."""
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats = np.concatenate([mfcc, d1, d2], axis=0)  # (39, T)
    pooled = np.concatenate([feats.mean(axis=1), feats.std(axis=1)])  # (78,)
    return pooled


def extract_egemaps(path: str, smile_extractor=None) -> np.ndarray:
    """eGeMAPSv02 functionals (88-dim) via openSMILE, computed directly from the file."""
    import opensmile
    if smile_extractor is None:
        smile_extractor = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    features = smile_extractor.process_file(path)
    return features.values.flatten()


def build_feature_table(data_dir: str, cache_path: str = None) -> pd.DataFrame:
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}")
        return pd.read_parquet(cache_path)

    import opensmile
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )

    wav_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.wav"), recursive=True))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under {data_dir}")

    rows = []
    for f in wav_files:
        try:
            label = parse_label(f)
            audio, sr = load_and_preprocess(f, target_sr=TARGET_SR)

            mfcc_vec = extract_mfcc(audio, sr)
            ege_vec = extract_egemaps(f, smile)

            row = {"path": f, "label": label}
            row.update({f"mfcc_{i}": v for i, v in enumerate(mfcc_vec)})
            row.update({f"ege_{i}": v for i, v in enumerate(ege_vec)})
            rows.append(row)
        except Exception as e:
            print(f"  [skip] {f}: {e}")

    df = pd.DataFrame(rows)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        df.to_parquet(cache_path)
        print(f"Cached features to {cache_path}")
    return df


def train_and_evaluate(df: pd.DataFrame, feature_prefix: str = "ege_", n_splits: int = 10):
    """Train RBF-SVM with StandardScaler, 10-fold CV, report UAR (= macro recall)."""
    feature_cols = [c for c in df.columns if c.startswith(feature_prefix)]
    X = df[feature_cols].values
    y = df["label"].values

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale")),
    ])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipe, X, y, cv=skf)

    uar = recall_score(y, y_pred, average="macro")  # UAR = unweighted average recall
    print(f"\n[{feature_prefix.strip('_')}] 10-fold CV UAR: {uar:.4f}")

    pipe.fit(X, y)  # refit on all data for the saved artifact
    return pipe, uar


def main():
    parser = argparse.ArgumentParser(description="Milestone 1: classical SER (MFCC + eGeMAPS + SVM)")
    parser.add_argument("--data_dir", required=True, help="Root dir of extracted RAVDESS wav files")
    parser.add_argument("--cache", default="cache/ravdess_features.parquet")
    parser.add_argument("--out_model", default="models/svm_egemaps.joblib")
    args = parser.parse_args()

    df = build_feature_table(args.data_dir, cache_path=args.cache)
    print(f"Loaded {len(df)} samples, {df['label'].nunique()} classes")

    print("\n--- MFCC-only baseline ---")
    _, uar_mfcc = train_and_evaluate(df, feature_prefix="mfcc_")

    print("\n--- eGeMAPS (88-dim) ---")
    model, uar_ege = train_and_evaluate(df, feature_prefix="ege_")

    os.makedirs(os.path.dirname(args.out_model) or ".", exist_ok=True)
    joblib.dump(model, args.out_model)
    print(f"\nSaved best model to {args.out_model}")
    print(f"Summary — MFCC UAR: {uar_mfcc:.4f} | eGeMAPS UAR: {uar_ege:.4f}")


if __name__ == "__main__":
    main()
