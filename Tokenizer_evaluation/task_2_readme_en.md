# Task #2 — Tokenizer Observation

## Task
Use the tokenizer of a small multilingual LLM (Qwen2.5-1.5B-Instruct) to compare tokenization granularity across Chinese, English, and Japanese text, compute tokens per character, and record observations.

## Method
- Script: provided starter, run locally on Windows in a conda environment (`llm-tasks`, Python 3.11)
- Metric: tok/char (number of tokens ÷ number of Unicode characters, punctuation included)

## Results
- Chinese tok/char **0.62–0.69**
- English tok/char **0.22–0.27**
- Japanese tok/char **0.58–0.73**

## Key findings
1. **Erhua is almost always split**: 花儿 → 花 + 儿, 玩儿 → 玩 + 儿, with 儿 as a separate token; but the lexicalized 那儿 is a single token. Linguistically, an erhua syllable is one unit and should be one token; BPE splits by corpus frequency, not by phonology.
2. **Parallel to Task #1**: Whisper deletes productive erhua and retains lexicalized erhua; the tokenizer splits productive erhua and merges lexicalized erhua. Two entirely different systems show the same pattern — productive suffixes are treated as separable components, lexicalized forms as wholes.
3. **Rare kanji fall back to bytes**: Japanese characters outside the vocabulary (児, 処) are split into byte-level tokens (rendered as �), while high-frequency strings like できます are single tokens. Segmentation is driven by corpus frequency.
4. **Arabic numerals split digit by digit**: '1.5' → ['1', '.', '5'] (by design, to help arithmetic); the Chinese numeral 十五 is a single token.

## Limitations
- Only one tokenizer tested (Qwen2.5); findings do not automatically generalize to other models.
- The tok/char denominator includes punctuation, so cross-language comparison is approximate.

## Outputs
- Chinese/English/Japanese tokenization outputs (including erhua probes)
