"""
Milestone 0 / Week 1 — Preprocessing
=====================================
Loads a raw audio file, converts it to the canonical pipeline format
(16 kHz, mono, normalized, silence-trimmed), and visualizes waveform /
STFT spectrogram / mel-spectrogram side by side.

Usage:
    python src/preprocessing.py --file path/to/clip.wav --out charts/m0_overview.png
"""
import argparse
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

TARGET_SR = 16000       # ASR/SER backbones (Wav2Vec2, HuBERT, Whisper) all expect 16 kHz mono
N_FFT = 400              # 25 ms window at 16 kHz (400 samples) — standard speech frame size
HOP_LENGTH = 160         # 10 ms hop at 16 kHz — gives 100 frames/sec, matches typical ASR frame rate
N_MELS = 80               # 80 mel bands is the de-facto standard for Whisper/wav2vec2-style front ends
# n_fft=400/hop=160 mirror the 25ms/10ms framing used by almost every modern speech
# transformer (Whisper, Wav2Vec2, HuBERT); n_mels=80 matches Whisper's mel filterbank
# size, which keeps our exploratory features directly comparable to what the
# pretrained encoders in Weeks 3-4 will consume internally.


def load_and_preprocess(path: str, target_sr: int = TARGET_SR, trim_db: float = 25.0):
    """Load -> mono -> resample -> normalize -> VAD (silence) trim."""
    audio, sr = librosa.load(path, sr=None, mono=False)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=0)

    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Peak-normalize to [-1, 1] to remove recording-level gain differences
    peak = np.max(np.abs(audio)) + 1e-9
    audio = audio / peak

    # Simple energy-based VAD trim: drop leading/trailing silence below trim_db
    trimmed, _ = librosa.effects.trim(audio, top_db=trim_db)

    return trimmed, sr


def plot_overview(audio: np.ndarray, sr: int, out_path: str, title: str = ""):
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    stft_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)

    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))

    librosa.display.waveshow(audio, sr=sr, ax=axes[0])
    axes[0].set_title(f"Waveform {title}")

    img1 = librosa.display.specshow(
        stft_db, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="hz", ax=axes[1]
    )
    axes[1].set_title("STFT Spectrogram (dB)")
    fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

    img2 = librosa.display.specshow(
        mel_db, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=axes[2]
    )
    axes[2].set_title("Mel Spectrogram (dB)")
    fig.colorbar(img2, ax=axes[2], format="%+2.0f dB")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Saved overview plot to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Week 1: preprocessing + visualization")
    parser.add_argument("--file", required=True, help="Path to a RAVDESS .wav file")
    parser.add_argument("--out", default="charts/m0_overview.png")
    args = parser.parse_args()

    audio, sr = load_and_preprocess(args.file)
    print(f"Loaded: {args.file}")
    print(f"Sample rate: {sr} Hz")
    print(f"Duration: {len(audio) / sr:.2f} s  ({len(audio)} samples)")

    plot_overview(audio, sr, args.out, title=os.path.basename(args.file))


if __name__ == "__main__":
    main()
