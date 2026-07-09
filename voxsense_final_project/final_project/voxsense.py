"""
Milestone 4 — Integration
============================
Single entry-point script. Takes a .wav path, runs the SER branch and the
ASR branch, fuses the results into one JSON report + human-readable summary.

Usage:
    python voxsense.py --file clip.wav
    python voxsense.py --file clip.wav --json_out report.json
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "src")

import joblib
import numpy as np
import torch

from preprocessing import load_and_preprocess, TARGET_SR
from ser_classical import extract_egemaps
from asr_pipeline import load_asr_model, transcribe_greedy


class VoxSense:
    """Loads both branches once, then exposes a single .process(wav_path) call."""

    def __init__(self, ser_model_path: str, asr_model_name: str = "facebook/wav2vec2-base-960h"):
        print("Loading SER model...")
        self.ser_model = joblib.load(ser_model_path)
        self.ser_model_name = f"eGeMAPS + {type(self.ser_model.named_steps['svm']).__name__}"

        print("Loading ASR model...")
        self.asr_model, self.asr_processor, self.device = load_asr_model(asr_model_name)
        self.asr_model_name = asr_model_name

    def process(self, wav_path: str) -> dict:
        start = time.time()

        audio, sr = load_and_preprocess(wav_path, target_sr=TARGET_SR)

        # --- Branch A: SER ---
        ege_vec = extract_egemaps(wav_path).reshape(1, -1)
        emotion_label = self.ser_model.predict(ege_vec)[0]
        if hasattr(self.ser_model, "predict_proba"):
            proba = self.ser_model.predict_proba(ege_vec)[0]
            confidence = float(np.max(proba))
        else:
            # SVC without probability=True only gives decision_function; approximate
            # a confidence-like score via softmax over the margins as a fallback.
            scores = self.ser_model.decision_function(ege_vec)[0]
            scores = np.atleast_1d(scores)
            exp = np.exp(scores - np.max(scores))
            confidence = float(np.max(exp / exp.sum()))

        # --- Branch B: ASR ---
        transcript = transcribe_greedy(audio, self.asr_model, self.asr_processor, self.device)
        transcript = transcript.strip().capitalize()

        elapsed = time.time() - start

        report = {
            "transcript": transcript,
            "emotion": {"label": emotion_label, "confidence": round(confidence, 2)},
            "asr_model": self.asr_model_name,
            "ser_model": self.ser_model_name,
            "processing_time_sec": round(elapsed, 2),
        }
        return report


def human_readable_summary(report: dict) -> str:
    return (
        f"Transcript: '{report['transcript']}' — "
        f"Detected emotion: {report['emotion']['label']} "
        f"({report['emotion']['confidence']:.2f} confidence)"
    )


def main():
    parser = argparse.ArgumentParser(description="VoxSense — emotion-aware speech interaction assistant")
    parser.add_argument("--file", required=True, help="Path to a .wav clip (5-15s)")
    parser.add_argument("--ser_model", default="models/svm_egemaps.joblib")
    parser.add_argument("--asr_model", default="facebook/wav2vec2-base-960h")
    parser.add_argument("--json_out", default=None, help="Optional path to also save the JSON report")
    args = parser.parse_args()

    vox = VoxSense(ser_model_path=args.ser_model, asr_model_name=args.asr_model)
    report = vox.process(args.file)

    print("\n" + json.dumps(report, indent=2))
    print("\n" + human_readable_summary(report))

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved report to {args.json_out}")


if __name__ == "__main__":
    main()
