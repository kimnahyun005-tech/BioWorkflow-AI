
from pathlib import Path
from collections import Counter
import json
import re
import unicodedata

import pandas as pd

BASE = Path(__file__).resolve().parent.parent

TRAIN_FILE = BASE / "data" / "train_balanced.csv"
VAL_FILE = BASE / "data" / "val_balanced.csv"

VOCAB_FILE = BASE / "configs" / "vocab.json"
REPORT_FILE = BASE / "results" / "vocab_report.json"

# ----------------------------------------
# 1. 토큰화 함수
# ----------------------------------------

TOKEN_PATTERN = re.compile(
    r"[가-힣]+|[a-z0-9]+(?:[-_./][a-z0-9]+)*",
    flags=re.IGNORECASE
)

def tokenize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()

    return TOKEN_PATTERN.findall(text)


# ----------------------------------------
# 2. 데이터 로드
# ----------------------------------------

train = pd.read_csv(
    TRAIN_FILE, dtype=str
).fillna("")

val = pd.read_csv(
    VAL_FILE, dtype=str
).fillna("")

print("\n========== 데이터 확인 ==========")
print("Train:", len(train))
print("Validation:", len(val))

assert len(train) == 352
assert len(val) == 98

# ----------------------------------------
# 3. Train만 사용해서 어휘 생성
# ----------------------------------------

token_counter = Counter()

for text in train["text"]:
    token_counter.update(tokenize(text))

special_tokens = {
    "<PAD>": 0,
    "<UNK>": 1
}

vocab = dict(special_tokens)

# 빈도 내림차순, 동일 빈도는 가나다순
sorted_tokens = sorted(
    token_counter.items(),
    key=lambda item: (-item[1], item[0])
)

for token, frequency in sorted_tokens:
    if token not in vocab:
        vocab[token] = len(vocab)

# ----------------------------------------
# 4. 토큰 -> 정수 ID 변환
# ----------------------------------------

def encode(text):
    tokens = tokenize(text)

    ids = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]

    return tokens, ids

# ----------------------------------------
# 5. OOV 측정
# ----------------------------------------

def calculate_oov(data):
    total_tokens = 0
    unknown_tokens = 0
    sentences_with_oov = 0

    for text in data["text"]:
        tokens, ids = encode(text)

        total_tokens += len(tokens)

        n_unknown = ids.count(vocab["<UNK>"])
        unknown_tokens += n_unknown

        if n_unknown > 0:
            sentences_with_oov += 1

    rate = (
        unknown_tokens / total_tokens
        if total_tokens > 0 else 0
    )

    return {
        "total_tokens": total_tokens,
        "unknown_tokens": unknown_tokens,
        "oov_rate": round(rate, 6),
        "sentences_with_oov": sentences_with_oov
    }

train_stats = calculate_oov(train)
val_stats = calculate_oov(val)

# ----------------------------------------
# 6. 샘플 출력
# ----------------------------------------

examples = []

for _, row in val.head(5).iterrows():
    tokens, ids = encode(row["text"])

    sample = {
        "id": row["id"],
        "text": row["text"],
        "tokens": tokens,
        "token_ids": ids,
        "unknown_tokens": [
            token
            for token in tokens
            if token not in vocab
        ]
    }

    examples.append(sample)

# ----------------------------------------
# 7. 파일 저장
# ----------------------------------------

for output in [VOCAB_FILE, REPORT_FILE]:
    if output.exists():
        raise FileExistsError(
            f"기존 파일 보호: {output}"
        )

VOCAB_FILE.parent.mkdir(
    parents=True, exist_ok=True
)

REPORT_FILE.parent.mkdir(
    parents=True, exist_ok=True
)

report = {
    "train_rows": len(train),
    "validation_rows": len(val),
    "vocab_size": len(vocab),
    "tokenizer": "regex_word_tokenizer_v1",
    "vocab_source": "train_balanced.csv only",
    "train": train_stats,
    "validation": val_stats,
    "examples": examples
}

with open(VOCAB_FILE, "w", encoding="utf-8") as f:
    json.dump(
        vocab, f, ensure_ascii=False, indent=2
    )

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        report, f, ensure_ascii=False, indent=2
    )

# ----------------------------------------
# 8. 결과 출력
# ----------------------------------------

print("\n========== 어휘 구축 결과 ==========")
print("어휘 사전 크기:", len(vocab))

print("\n[Train OOV]")
print(train_stats)

print("\n[Validation OOV]")
print(val_stats)

print("\n[Validation 인코딩 예시]")

for sample in examples[:3]:
    print("\nID:", sample["id"])
    print("원문:", sample["text"])
    print("토큰:", sample["tokens"])
    print("ID:", sample["token_ids"])
    print("미등록 토큰:", sample["unknown_tokens"])

print("\n저장 완료:")
print(VOCAB_FILE)
print(REPORT_FILE)
print("==================================")
