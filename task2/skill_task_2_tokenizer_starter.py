# Skill Task #2 starter — Tokenizer observation (Qwen2.5-1.5B-Instruct)
# Run:  pip install transformers   (no torch needed for the tokenizer)
#       python skill_task_2_tokenizer_starter.py
# Verified 2026-11-16 in this workspace with transformers 5.23.0:
# vocab size 151,643. Reference output is in the proposal that delivered
# this file; run it yourself and compare your numbers before writing your
# 3 observations — if your counts differ, something in your setup differs.
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
print("vocab size:", tok.vocab_size)


def pieces(s):
    ids = tok.encode(s)
    # decode([i]) per token; a lone byte-level token shows as replacement
    # character — that itself is the signal that the character fell back
    # to byte-level tokenisation (see 児 / 処 below).
    return [tok.decode([i]) for i in ids]


groups = {
    "A 日常": {
        "zh": "今天天气很好，我们去公园散步吧。",
        "en": "The weather is nice today, let's go for a walk in the park.",
        "ja": "今日は天気がいいので、公園に散歩に行きましょう。",
    },
    "B 儿化/语音": {
        "zh": "普通话的儿化音在北京话里很常见。",
        "en": "Erhua is very common in Beijing Mandarin.",
        "ja": "北京語では児化音がとても一般的です。",
    },
    "C 技术": {
        "zh": "这个模型有十五亿个参数，可以处理中文、英文和日文。",
        "en": "This model has 1.5 billion parameters and can process Chinese, English, and Japanese.",
        "ja": "このモデルは15億のパラメータがあり、中国語、英語、日本語を処理できます。",
    },
}

for name, d in groups.items():
    print(f"\n== {name} ==")
    for lang, s in d.items():
        p = pieces(s)
        print(f"{lang}: n_tokens={len(p)} n_chars={len(s)} tok/char={len(p)/len(s):.2f}")
        print("   pieces:", p)

print("\n== 儿化专项 ==")
for s in ["这朵花儿真好看。", "小孩儿在那儿玩儿。", "花", "花儿", "那儿", "玩儿", "儿化音"]:
    print(repr(s), pieces(s))

print("\n== 标点 / 数字 ==")
for s in ["你好！", "你好!", "你好，世界。", "Hello, world!", "1.5", "十五亿", "15億", "児", "処理できます"]:
    print(repr(s), pieces(s))
