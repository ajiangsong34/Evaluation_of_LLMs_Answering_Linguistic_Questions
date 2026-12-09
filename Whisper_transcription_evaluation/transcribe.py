"""Transcribe audio with Whisper small and evaluate character error rate.

Install dependencies with: python -m pip install torch transformers soundfile scipy
Run with: python transcribe.py
"""

import csv
import json
import math
from pathlib import Path
import unicodedata


# Resolve inputs and outputs relative to this script.
ROOT = Path(__file__).resolve().parent


def normalize(text):
    # Normalize Unicode and omit punctuation and whitespace from CER.
    return "".join(
        char for char in unicodedata.normalize("NFC", text)
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def edit_distance(reference, hypothesis):
    # Each cell measures the edit distance between two prefixes.
    # Only the previous row is needed to compute the next one.
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j] + 1,  # Delete a reference character.
                current[j - 1] + 1,  # Insert a hypothesis character.
                previous[j - 1] + (ref_char != hyp_char),  # Match or substitute.
            ))
        previous = current
    return previous[-1]


def main():
    import soundfile
    import torch
    from scipy.signal import resample_poly
    from transformers import pipeline

    references = json.loads((ROOT / "references.json").read_text(encoding="utf-8"))
    audio_files = sorted(path for path in (ROOT / "audio").iterdir() if path.is_file())
    if not audio_files:
        raise ValueError("No files found in audio/")
    # Validate references before loading the model. Each CER needs a nonzero denominator.
    missing = [path.name for path in audio_files if not normalize(references.get(path.name, ""))]
    if missing:
        raise ValueError(f"Missing or empty references for {', '.join(missing)}")

    transcribe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        device=0 if torch.cuda.is_available() else -1,
    )
    target_rate = transcribe.feature_extractor.sampling_rate
    rows = []
    for path in audio_files:
        # Average channels to mono and resample to Whisper's input rate.
        samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
        samples = samples.mean(axis=1)
        if rate != target_rate:
            divisor = math.gcd(rate, target_rate)
            samples = resample_poly(samples, target_rate // divisor, rate // divisor)
        # Timestamps enable Whisper to process recordings longer than 30 seconds.
        hypothesis = transcribe(
            {"raw": samples, "sampling_rate": target_rate},
            return_timestamps=True,
            generate_kwargs={"language": "zh", "task": "transcribe"},
        )["text"].strip()
        reference = references[path.name]
        # Score the normalized text and retain both original strings in the CSV.
        normalized_reference = normalize(reference)
        errors = edit_distance(normalized_reference, normalize(hypothesis))
        count = len(normalized_reference)
        rows.append([path.name, reference, hypothesis, errors, count, errors / count])
        print(f"{path.name}: {errors}/{count} errors", flush=True)

    # Corpus CER divides total edits by total reference characters.
    errors = sum(row[3] for row in rows)
    count = sum(row[4] for row in rows)
    rows.append(["TOTAL", "", "", errors, count, errors / count])
    # The UTF-8 BOM helps spreadsheet apps recognize the Chinese text.
    with (ROOT / "results.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([
            "filename", "reference", "transcription", "character_errors",
            "reference_characters", "cer",
        ])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
