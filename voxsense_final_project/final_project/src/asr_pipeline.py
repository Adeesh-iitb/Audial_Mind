"""
Milestone 3 — Week 4: ASR (Classical Track)
=============================================
Runs facebook/wav2vec2-base-960h CTC inference over an evaluation split
(LibriSpeech test-clean or Common Voice), decodes greedily and (optionally)
with a pyctcdecode + KenLM n-gram language model, and reports the WER/CER
delta between the two decoding strategies.

Expected eval_dir layout (LibriSpeech-style):
    eval_dir/
        clip_0001.wav
        clip_0001.txt   <- reference transcript, plain text
        clip_0002.wav
        clip_0002.txt
        ...

Usage:
    python src/asr_pipeline.py --eval_dir path/to/test-clean-subset \
        --lm_path optional/path/to/lm.arpa --out_csv charts/m3_wer_report.csv
"""
import argparse
import glob
import os

import jiwer
import numpy as np
import pandas as pd
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from preprocessing import load_and_preprocess, TARGET_SR

MODEL_NAME = "facebook/wav2vec2-base-960h"

NORM_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.Strip(),
])


def load_asr_model(model_name: str = MODEL_NAME, device: str = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    model.eval().to(device)
    return model, processor, device


@torch.no_grad()
def transcribe_greedy(audio: np.ndarray, model, processor, device) -> str:
    inputs = processor(audio, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    logits = model(**inputs).logits
    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)[0]


def build_lm_decoder(processor, lm_path: str):
    """Optional pyctcdecode + KenLM n-gram decoder. Requires kenlm + an .arpa/.bin LM."""
    from pyctcdecode import build_ctcdecoder

    vocab = list(processor.tokenizer.get_vocab().keys())
    # pyctcdecode expects blank token last / space handled internally; this is a
    # minimal wiring example — swap in a properly sorted vocab for production use.
    decoder = build_ctcdecoder(vocab, kenlm_model_path=lm_path)
    return decoder


@torch.no_grad()
def transcribe_with_lm(audio: np.ndarray, model, processor, device, decoder) -> str:
    inputs = processor(audio, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    logits = model(**inputs).logits.cpu().numpy()[0]
    text = decoder.decode(logits)
    return text


def evaluate_split(eval_dir: str, lm_path: str = None):
    model, processor, device = load_asr_model()
    decoder = build_lm_decoder(processor, lm_path) if lm_path else None

    wav_files = sorted(glob.glob(os.path.join(eval_dir, "*.wav")))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {eval_dir}")

    rows = []
    for wav_path in wav_files:
        txt_path = os.path.splitext(wav_path)[0] + ".txt"
        if not os.path.exists(txt_path):
            print(f"  [skip] no reference transcript for {wav_path}")
            continue
        reference = open(txt_path, encoding="utf-8").read().strip()

        audio, sr = load_and_preprocess(wav_path, target_sr=TARGET_SR)
        greedy_hyp = transcribe_greedy(audio, model, processor, device)
        lm_hyp = transcribe_with_lm(audio, model, processor, device, decoder) if decoder else None

        rows.append({
            "file": os.path.basename(wav_path),
            "reference": reference,
            "greedy_hyp": greedy_hyp,
            "lm_hyp": lm_hyp,
        })

    return pd.DataFrame(rows)


def compute_metrics(df: pd.DataFrame, hyp_col: str):
    refs = df["reference"].tolist()
    hyps = df[hyp_col].tolist()
    wer_score = jiwer.wer(refs, hyps, reference_transform=NORM_TRANSFORM, hypothesis_transform=NORM_TRANSFORM)
    cer_score = jiwer.cer(refs, hyps, reference_transform=NORM_TRANSFORM, hypothesis_transform=NORM_TRANSFORM)
    return wer_score, cer_score


def main():
    parser = argparse.ArgumentParser(description="Milestone 3: ASR inference + WER/CER")
    parser.add_argument("--eval_dir", required=True, help="Dir of .wav + matching .txt reference files")
    parser.add_argument("--lm_path", default=None, help="Optional KenLM .arpa/.bin for LM-boosted decoding")
    parser.add_argument("--out_csv", default="charts/m3_wer_report.csv")
    args = parser.parse_args()

    df = evaluate_split(args.eval_dir, lm_path=args.lm_path)
    print(f"Transcribed {len(df)} clips")

    wer_greedy, cer_greedy = compute_metrics(df, "greedy_hyp")
    print(f"\nGreedy decode  — WER: {wer_greedy:.4f}  CER: {cer_greedy:.4f}")

    if args.lm_path:
        wer_lm, cer_lm = compute_metrics(df, "lm_hyp")
        print(f"LM decode      — WER: {wer_lm:.4f}  CER: {cer_lm:.4f}")
        print(f"WER delta (greedy - LM): {wer_greedy - wer_lm:+.4f}")

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved per-clip results to {args.out_csv}")


if __name__ == "__main__":
    main()
