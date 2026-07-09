# VoxSense — Emotion-Aware Speech Interaction Assistant

End-to-end pipeline that takes a short speech clip and produces (1) a
transcript and (2) the speaker's emotional state, fused into a single report.

Implements the **Classical Track** from the AudialMind capstone brief:
MFCC/eGeMAPS + SVM for SER, `wav2vec2-base-960h` (CTC, inference-only) for ASR.
Milestone 2's frozen-embedding comparison (HuBERT + linear probe) is included
as an extra script (`src/ser_transformer.py`) for the M1-vs-M2 analysis.

## Project layout

```
final_project/
├── README.md
├── requirements.txt
├── voxsense.py              # Milestone 4 — single entry-point CLI
├── src/
│   ├── preprocessing.py     # Milestone 0 — load/resample/trim + waveform/STFT/mel plots
│   ├── ser_classical.py     # Milestone 1 — MFCC + eGeMAPS + SVM, 10-fold UAR
│   ├── ser_transformer.py   # Milestone 2 — frozen HuBERT embeddings + layer-wise probe
│   └── asr_pipeline.py      # Milestone 3 — Wav2Vec2-CTC inference + WER/CER
├── charts/                  # plots/tables land here
├── cache/                   # feature/embedding caches (created on first run)
└── models/                  # trained model artifacts (created on first run)
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Notes:
- `opensmile` ships prebuilt binaries for macOS/Linux/Windows — no separate
  compilation needed.
- `pyctcdecode` + `kenlm` are only required if you pass `--lm_path` to the
  ASR script; greedy decoding works without them.
- A GPU is optional but speeds up the transformer-embedding script
  (`ser_transformer.py`) significantly. Everything else runs fine on CPU
  within the brief's <30 min budget.

## Datasets

- **RAVDESS** (SER): download from https://zenodo.org/record/1188976 and
  extract so that `.wav` files are discoverable under one root directory
  (nested `Actor_XX/` subfolders are fine — the scripts glob recursively).
- **ASR eval split**: a small slice of LibriSpeech `test-clean`
  (https://www.openslr.org/12) or Common Voice
  (https://commonvoice.mozilla.org/en/datasets). Lay it out as pairs of
  `clip.wav` / `clip.txt` (reference transcript) in one directory — see
  `src/asr_pipeline.py` docstring for the exact layout.

## Running each milestone

```bash
# M0 — preprocessing sanity check + waveform/STFT/mel plot
python src/preprocessing.py --file path/to/RAVDESS/Actor_01/03-01-01-01-01-01-01.wav \
    --out charts/m0_overview.png

# M1 — classical SER (MFCC + eGeMAPS + SVM), 10-fold UAR
python src/ser_classical.py --data_dir path/to/RAVDESS \
    --cache cache/ravdess_features.parquet --out_model models/svm_egemaps.joblib

# M2 — frozen HuBERT embeddings, layer-wise probing, M1-vs-M2 comparison
python src/ser_transformer.py --data_dir path/to/RAVDESS \
    --embed_cache cache/ravdess_hubert_embeddings.npz \
    --egemaps_cache cache/ravdess_features.parquet \
    --out_chart charts/m2_layerwise_uar.png

# M3 — Wav2Vec2-CTC ASR inference + WER/CER
python src/asr_pipeline.py --eval_dir path/to/librispeech_subset \
    --out_csv charts/m3_wer_report.csv
    # add --lm_path path/to/lm.arpa to also report LM-decoded WER delta
```

## Running the full assistant (Milestone 4)

One command, after M1 has produced `models/svm_egemaps.joblib`:

```bash
python voxsense.py --file clip.wav
```

Example output:

```json
{
  "transcript": "I can't believe this happened again.",
  "emotion": {"label": "angry", "confidence": 0.81},
  "asr_model": "facebook/wav2vec2-base-960h",
  "ser_model": "eGeMAPS + SVC",
  "processing_time_sec": 1.42
}

Transcript: 'I can't believe this happened again.' — Detected emotion: angry (0.81 confidence)
```

## Final report (Milestone 5)

Not included here — see the capstone brief for the required 3–5 page PDF
(architecture diagram, M1–M3 metrics table, "more compute/time" section,
one documented failure case).
