# Task #1 — Whisper Baseline Transcription

## Task
Transcribe Mandarin recordings with a Hugging Face transformers Whisper model, record the transcripts and error types, focusing on erhua (rhotacization), tone, and proper nouns.

## Method
- Audio: 7 self-recorded erhua probe sentences
- Script: `transcribe.py` (written by Codex, run and reviewed by me)
- Metric: character error rate (CER), computed after stripping punctuation, aggregated at corpus level

## Result
- **Overall CER 21.4% (25/117 characters)**

## Key findings
1. **Productive erhua suffixes are systematically deleted**: the 儿 in 边儿, 弯儿, 票儿, 口儿, 辫儿, 凳儿, 棍儿 is dropped in every case. The deleted suffixes are mostly diminutive in function, while the roots are recognized correctly.
2. **Lexicalized erhua is retained**: 今儿个, 天儿, 事儿 are transcribed in full — the model remembers words, not the rule.
3. **Substitution errors are mostly same-tone**: 兜 (dōu) → 端 (duān), 升旗 (shēng qí) → 升级 (shēng jí), 越 (yuè) → 跃 (yuè). Tone cues are in fact being used; what fails is the segmental content.
4. **Numeral normalization inflates CER**: 三百六十五 → 365 is semantically correct but counts as character errors.
5. **Local decoding ignores global semantics**: "去天安门看升级" ("go to Tiananmen to watch an upgrade") is semantically incoherent, yet the model performs no global consistency check. The proper noun 校区 ("campus") was misrecognized as 小学 ("elementary school").

## Limitations
- Only 7 sentences; pilot scale, findings are directional.
- The CER calculation does not account for numeral normalization, so the true error rate is below 21.4%.

## Outputs
- `results.csv` (transcripts vs. references)
- `transcribe.py` (transcription script)
