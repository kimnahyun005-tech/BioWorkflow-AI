
from pathlib import Path
import sys
import random
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parent.parent

# 모델 A의 tokenizer_utils를 찾을 수 있도록 설정
sys.path.insert(0, str(BASE))

VAL_FILE = BASE / "data" / "val_balanced.csv"
RESULT_FILE = BASE / "results" / "robustness_comparison.csv"
INPUT_FILE = BASE / "results" / "robustness_inputs.csv"

THRESHOLD = 0.5

MODEL_FILES = {
    "A": (
        "model_A_type_fixed.joblib",
        "model_A_intent_fixed.joblib",
        "model_A_labels.joblib"
    ),
    "B": (
        "model_B_type.joblib",
        "model_B_intent.joblib",
        "model_B_labels.joblib"
    ),
    "C": (
        "model_C_type.joblib",
        "model_C_intent.joblib",
        "model_C_labels.joblib"
    )
}

# -----------------------------
# 1. 데이터 및 모델 불러오기
# -----------------------------

val = pd.read_csv(
    VAL_FILE, dtype=str
).fillna("")

if len(val) != 98:
    raise ValueError("Validation 데이터 개수 확인 필요")

models = {}

for name, filenames in MODEL_FILES.items():
    type_file, intent_file, labels_file = filenames

    models[name] = {
        "type": joblib.load(BASE / "models" / type_file),
        "intent": joblib.load(BASE / "models" / intent_file),
        "labels": joblib.load(BASE / "models" / labels_file)
    }

# -----------------------------
# 2. 띄어쓰기 오류 생성
# -----------------------------

def remove_space(text, rng):
    matches = list(re.finditer(
        r"(?<=[가-힣]) +(?=[가-힣])",
        text
    ))

    if not matches:
        return text

    match = rng.choice(matches)

    return (
        text[:match.start()]
        + text[match.end():]
    )

# -----------------------------
# 3. 오타 생성
# -----------------------------

COMMON_TYPOS = [
    ("싶어요", "시퍼요"),
    ("싶어", "시퍼"),
    ("알려줘", "알려조"),
    ("해주세요", "해주세여"),
    ("추천해줘", "추천해조"),
    ("어떻게", "어떠케"),
    ("궁금해", "궁금행"),
    ("하려고", "할려고"),
    ("필요해", "필요햬"),
    ("도와줘", "도와조"),
    ("하고", "하구")
]

PROTECTED = (
    "안", "않", "없", "말고", "제외",
    "빼고", "이미", "완료", "대신", "못"
)

def add_typo(text, rng):
    candidates = [
        (source, target)
        for source, target in COMMON_TYPOS
        if source in text
    ]

    if candidates:
        source, target = rng.choice(candidates)
        return text.replace(source, target, 1)

    # 대체 후보가 없으면 단어 내부 글자 교환
    matches = [
        m for m in re.finditer(r"[가-힣]{4,}", text)
        if not any(
            term in m.group()
            for term in PROTECTED
        )
    ]

    if not matches:
        return text

    match = rng.choice(matches)
    word = match.group()

    pos = rng.randrange(1, len(word) - 2)

    altered = (
        word[:pos]
        + word[pos + 1]
        + word[pos]
        + word[pos + 2:]
    )

    return (
        text[:match.start()]
        + altered
        + text[match.end():]
    )

# -----------------------------
# 4. 평가 함수
# -----------------------------

def evaluate(data, texts, model):
    type_pred = model["type"].predict(texts)

    type_acc = accuracy_score(
        data["request_type"], type_pred
    )

    # 실제 정답이 SPECIFIC_TASK인 문장만 평가
    specific_mask = (
        data["request_type"] == "SPECIFIC_TASK"
    ).to_numpy()

    specific_data = data.loc[specific_mask]
    specific_texts = [
        text for text, selected
        in zip(texts, specific_mask)
        if selected
    ]

    if len(specific_texts) == 0:
        return None

    mlb = model["labels"]

    gold = mlb.transform([
        labels.split("|")
        for labels in specific_data["intent_labels"]
    ])

    probabilities = model["intent"].predict_proba(
        specific_texts
    )

    predicted = (
        probabilities >= THRESHOLD
    ).astype(int)

    return {
        "type_accuracy": float(type_acc),
        "intent_macro_f1": float(f1_score(
            gold, predicted,
            average="macro",
            zero_division=0
        )),
        "intent_micro_f1": float(f1_score(
            gold, predicted,
            average="micro",
            zero_division=0
        )),
        "exact_match": float(accuracy_score(
            gold, predicted
        ))
    }

# -----------------------------
# 5. 동일 Validation 문장 변형
# -----------------------------

originals = val["text"].tolist()

spacing_rng = random.Random(2026)
typo_rng = random.Random(2027)

conditions = {
    "spacing": [
        remove_space(text, spacing_rng)
        for text in originals
    ],
    "typo": [
        add_typo(text, typo_rng)
        for text in originals
    ]
}

result_rows = []
input_rows = []

for condition, modified in conditions.items():

    # 실제로 문장이 바뀐 행만 평가
    indices = [
        i for i in range(len(originals))
        if originals[i] != modified[i]
    ]

    if not indices:
        print(f"{condition}: 변경된 문장 없음")
        continue

    subset = val.iloc[indices].copy()

    clean_texts = [
        originals[i] for i in indices
    ]

    noisy_texts = [
        modified[i] for i in indices
    ]

    for idx in indices:
        input_rows.append({
            "id": val.iloc[idx]["id"],
            "condition": condition,
            "original": originals[idx],
            "modified": modified[idx],
            "request_type": val.iloc[idx]["request_type"],
            "intent_labels": val.iloc[idx]["intent_labels"]
        })

    print(f"\n========== {condition.upper()} ==========")
    print("변형된 문장:", len(indices))
    print(
        "이 중 분석 목적 평가 문장:",
        (subset["request_type"] == "SPECIFIC_TASK").sum()
    )

    for name, model in models.items():
        clean = evaluate(
            subset, clean_texts, model
        )

        noisy = evaluate(
            subset, noisy_texts, model
        )

        result_rows.append({
            "condition": condition,
            "model": name,
            "changed_rows": len(indices),
            "intent_rows": int(
                (subset["request_type"] == "SPECIFIC_TASK").sum()
            ),
            "clean_type_acc": clean["type_accuracy"],
            "noisy_type_acc": noisy["type_accuracy"],
            "clean_macro_f1": clean["intent_macro_f1"],
            "noisy_macro_f1": noisy["intent_macro_f1"],
            "macro_f1_change": (
                noisy["intent_macro_f1"]
                - clean["intent_macro_f1"]
            ),
            "clean_exact": clean["exact_match"],
            "noisy_exact": noisy["exact_match"],
            "exact_change": (
                noisy["exact_match"]
                - clean["exact_match"]
            )
        })

        print(
            f"{name}: "
            f"Macro-F1 {clean['intent_macro_f1']:.4f}"
            f" → {noisy['intent_macro_f1']:.4f}, "
            f"Exact {clean['exact_match']:.4f}"
            f" → {noisy['exact_match']:.4f}, "
            f"Type Acc {clean['type_accuracy']:.4f}"
            f" → {noisy['type_accuracy']:.4f}"
        )

# -----------------------------
# 6. 결과 저장
# -----------------------------

for path in [RESULT_FILE, INPUT_FILE]:
    if path.exists():
        raise FileExistsError(
            f"기존 결과 파일 보호: {path}"
        )

pd.DataFrame(result_rows).to_csv(
    RESULT_FILE,
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(input_rows).to_csv(
    INPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 저장 완료 ==========")
print(RESULT_FILE)
print(INPUT_FILE)
print("================================")
