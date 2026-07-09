"""
Milestone 2 — Week 3: Frozen transformer embeddings for SER
==============================================================
Extract frozen HuBERT/Wav2Vec2 hidden states (mean-pooled) for RAVDESS,
run a layer-wise probing sweep (which encoder layer gives best UAR?),
train a linear probe on the best layer, and compare against the
eGeMAPS+SVM baseline from Milestone 1.

Usage:
    python src/ser_transformer.py --data_dir path/to/RAVDESS \
        --egemaps_cache cache/ravdess_features.parquet \
        --out_chart charts/m2_layerwise_uar.png
"""
import argparse
import glob
import os

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import HubertModel, Wav2Vec2FeatureExtractor

from preprocessing import load_and_preprocess, TARGET_SR
from ser_classical import parse_label

MODEL_NAME = "facebook/hubert-base-ls960"


def load_backbone(model_name: str = MODEL_NAME, device: str = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = HubertModel.from_pretrained(model_name, output_hidden_states=True)
    model.eval().to(device)
    return model, extractor, device


@torch.no_grad()
def extract_all_layer_embeddings(audio: np.ndarray, model, extractor, device) -> np.ndarray:
    """Returns (num_layers+1, hidden_dim) — mean-pooled hidden state per layer."""
    inputs = extractor(audio, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model(**inputs)
    # hidden_states: tuple of (1, T, H), length = num_layers + 1 (incl. embedding layer)
    pooled = torch.stack([h.mean(dim=1).squeeze(0) for h in out.hidden_states])  # (L+1, H)
    return pooled.cpu().numpy()


def build_embedding_tensor(data_dir: str, cache_path: str = None):
    """Returns (embeddings[N, L+1, H], labels[N])."""
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached embeddings from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        return data["embeddings"], data["labels"]

    model, extractor, device = load_backbone()
    wav_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.wav"), recursive=True))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under {data_dir}")

    all_embeds, labels = [], []
    for f in wav_files:
        try:
            label = parse_label(f)
            audio, sr = load_and_preprocess(f, target_sr=TARGET_SR)
            emb = extract_all_layer_embeddings(audio, model, extractor, device)
            all_embeds.append(emb)
            labels.append(label)
        except Exception as e:
            print(f"  [skip] {f}: {e}")

    embeddings = np.stack(all_embeds)  # (N, L+1, H)
    labels = np.array(labels)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez_compressed(cache_path, embeddings=embeddings, labels=labels)
        print(f"Cached embeddings to {cache_path}")

    return embeddings, labels


def layerwise_probe_sweep(embeddings: np.ndarray, labels: np.ndarray, n_splits: int = 10):
    """Train a LinearSVC probe per layer, return list of (layer_idx, uar)."""
    n_layers = embeddings.shape[1]
    results = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    for layer in range(n_layers):
        X = embeddings[:, layer, :]
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(C=1.0, max_iter=5000)),
        ])
        y_pred = cross_val_predict(pipe, X, labels, cv=skf)
        uar = recall_score(labels, y_pred, average="macro")
        results.append((layer, uar))
        print(f"  Layer {layer:2d}: UAR = {uar:.4f}")

    return results


def plot_layerwise(results, out_path: str):
    layers = [r[0] for r in results]
    uars = [r[1] for r in results]
    plt.figure(figsize=(8, 4))
    plt.plot(layers, uars, marker="o")
    plt.xlabel("Transformer layer (0 = embedding output)")
    plt.ylabel("UAR (10-fold CV)")
    plt.title("Layer-wise SER probing — HuBERT-base")
    plt.grid(alpha=0.3)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved layer-wise chart to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Milestone 2: frozen embeddings + linear probe")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--embed_cache", default="cache/ravdess_hubert_embeddings.npz")
    parser.add_argument("--egemaps_cache", default="cache/ravdess_features.parquet",
                         help="Milestone 1 feature cache, used for the final comparison")
    parser.add_argument("--out_chart", default="charts/m2_layerwise_uar.png")
    args = parser.parse_args()

    embeddings, labels = build_embedding_tensor(args.data_dir, cache_path=args.embed_cache)
    print(f"\nLoaded embeddings: {embeddings.shape} (N, layers, hidden_dim)")

    print("\n--- Layer-wise probing sweep ---")
    results = layerwise_probe_sweep(embeddings, labels)
    plot_layerwise(results, args.out_chart)

    best_layer, best_uar = max(results, key=lambda r: r[1])
    print(f"\nBest layer: {best_layer} with UAR = {best_uar:.4f}")

    if os.path.exists(args.egemaps_cache):
        df = pd.read_parquet(args.egemaps_cache)
        ege_cols = [c for c in df.columns if c.startswith("ege_")]
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVC := __import__("sklearn.svm", fromlist=["SVC"]).SVC(kernel="rbf", C=10.0))])
        y_pred = cross_val_predict(pipe, df[ege_cols].values, df["label"].values, cv=skf)
        uar_ege = recall_score(df["label"].values, y_pred, average="macro")

        print("\n=== Milestone 1 vs Milestone 2 comparison ===")
        print(f"eGeMAPS + SVM UAR:            {uar_ege:.4f}")
        print(f"Frozen HuBERT (layer {best_layer}) + linear probe UAR: {best_uar:.4f}")
        winner = "transformer embeddings" if best_uar > uar_ege else "eGeMAPS+SVM"
        print(f"Winner: {winner}")
        print(
            "Analysis: transformer embeddings tend to win when prosodic cues are "
            "entangled with phonetic content the self-supervised model already "
            "encodes (e.g. stress patterns), whereas eGeMAPS can match or beat them "
            "when emotion is carried mainly by low-level acoustic descriptors "
            "(pitch/energy contours) that functionals summarize explicitly and a "
            "mean-pooled embedding partially washes out."
        )
    else:
        print(f"\n(No eGeMAPS cache found at {args.egemaps_cache} — skipping M1 vs M2 comparison. "
              f"Run ser_classical.py first to enable it.)")


if __name__ == "__main__":
    main()
