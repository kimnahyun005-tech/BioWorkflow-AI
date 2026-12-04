
from pathlib import Path
import json
import random
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report
)

BASE = Path(__file__).resolve().parent.parent

TRAIN = BASE / "data" / "train_balanced.csv"
VAL = BASE / "data" / "val_balanced.csv"

MODEL_DIR = BASE / "models"
RESULT_DIR = BASE / "results"

LABELS = [
    "DEG", "COEXPRESSION", "DISEASE_GENE",
    "COMPOUND_TARGET", "PPI", "ENRICHMENT",
    "DOCKING", "MD", "STRUCTURE_VIS"
]

TYPES = [
    "SPECIFIC_TASK", "BROAD_GOAL",
    "NEEDS_CLARIFICATION", "OUT_OF_SCOPE"
]

THRESHOLD = 0.5
SEED = 42

# 의미를 바꾸면 안 되는 표현은 글자 교환에서 보호
PROTECTED = (
    "안", "않", "없", "말고", "제외",
    "빼고", "이미", "완료", "대신",
    "못", "필요", "분석", "도킹",
    "유전자", "단백질", "공동발현",
    "차등발현", "풍부도", "동역학",
    "시뮬레이션", "네트워크",
    "질병", "결합", "표적", "구조"
)


# =====================================
# 1. 데이터 증강 함수
# =====================================

def augment_text(text, rng):
    text = str(text)

    options = {
        "spacing": [],
        "swap": []
    }

    # 띄어쓰기 오류: 한국어 단어 사이 공백 하나 제거
    for match in re.finditer(
        r"(?<=[가-힣])\s+(?=[가-힣])", text
    ):
        options["spacing"].append((
            match.start(), match.end(), ""
        ))

    # 오타: 일반 단어의 내부 글자 두 개 위치 교환
    for match in re.finditer(r"[가-힣]{4,}", text):
        word = match.group()

        if any(term in word for term in PROTECTED):
            continue

        pos = rng.randrange(1, len(word) - 2)

        altered = (
            word[:pos]
            + word[pos + 1]
            + word[pos]
            + word[pos + 2:]
        )

        if altered != word:
            options["swap"].append((
                match.start(), match.end(), altered
            ))

    available = [
        name for name, values in options.items()
        if values
    ]

    if not available:
        return text, "unchanged"

    kind = rng.choice(available)
    start, end, replacement = rng.choice(options[kind])

    changed = (
        text[:start] + replacement + text[end:]
    )

    return changed, kind


def make_vectorizer():
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        lowercase=True
    )


def make_classifier():
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    )


def split_labels(value):
    return value.split("|") if value else []


def to_label_string(row):
    return "|".join(
        label for label, active
        in zip(LABELS, row) if active
    )


# =====================================
# 2. 데이터 로드 및 검증
# =====================================

train = pd.read_csv(TRAIN, dtype=str).fillna("")
val = pd.read_csv(VAL, dtype=str).fillna("")

assert len(train) == 352
assert len(val) == 98

assert not (
    set(train["scenario_group"])
    & set(val["scenario_group"])
)

outputs = {
    "type": MODEL_DIR / "model_C_type.joblib",
    "intent": MODEL_DIR / "model_C_intent.joblib",
    "labels": MODEL_DIR / "model_C_labels.joblib",
    "metrics": RESULT_DIR / "model_C_metrics.json",
    "augmentation": RESULT_DIR / "model_C_augmentation.csv",
    "type_predictions": RESULT_DIR / "model_C_type_predictions.csv",
    "predictions": RESULT_DIR / "model_C_intent_predictions.csv"
}

for path in outputs.values():
    if path.exists():
        raise FileExistsError(
            f"기존 파일 보호: {path}"
        )

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# 3. Train에만 데이터 증강 적용
# =====================================

rng = random.Random(SEED)
augmented_rows = []

for _, row in train.iterrows():
    changed, kind = augment_text(row["text"], rng)

    if changed == row["text"]:
        continue

    new_row = row.copy()
    new_row["id"] = row["id"] + "_AUG"
    new_row["text"] = changed
    new_row["augmentation_type"] = kind

    augmented_rows.append(new_row)

augmented = pd.DataFrame(augmented_rows)

train_aug = pd.concat(
    [train, augmented],
    ignore_index=True
)

# =====================================
# 4. 요청 유형 분류
# =====================================

type_model = Pipeline([
    ("tfidf", make_vectorizer()),
    ("classifier", make_classifier())
])

type_model.fit(
    train_aug["text"],
    train_aug["request_type"]
)

type_pred = type_model.predict(val["text"])

type_acc = accuracy_score(
    val["request_type"], type_pred
)

type_macro = f1_score(
    val["request_type"], type_pred,
    labels=TYPES,
    average="macro",
    zero_division=0
)

# =====================================
# 5. 분석 목적 다중 라벨 분류
# =====================================

train_specific = train_aug[
    train_aug["request_type"] == "SPECIFIC_TASK"
].copy()

val_specific = val[
    val["request_type"] == "SPECIFIC_TASK"
].copy()

mlb = MultiLabelBinarizer(classes=LABELS)

y_train = mlb.fit_transform(
    train_specific["intent_labels"].apply(split_labels)
)

y_val = mlb.transform(
    val_specific["intent_labels"].apply(split_labels)
)

intent_model = Pipeline([
    ("tfidf", make_vectorizer()),
    ("classifier", OneVsRestClassifier(
        make_classifier()
    ))
])

intent_model.fit(
    train_specific["text"], y_train
)

probs = intent_model.predict_proba(
    val_specific["text"]
)

y_pred = (probs >= THRESHOLD).astype(int)

intent_micro = f1_score(
    y_val, y_pred, average="micro",
    zero_division=0
)

intent_macro = f1_score(
    y_val, y_pred, average="macro",
    zero_division=0
)

intent_samples = f1_score(
    y_val, y_pred, average="samples",
    zero_division=0
)

intent_exact = accuracy_score(y_val, y_pred)

# =====================================
# 6. 모델 B와 비교
# =====================================

with open(
    RESULT_DIR / "model_B_metrics.json",
    encoding="utf-8"
) as f:
    b_metrics = json.load(f)

comparisons = [
    ("Request Accuracy",
     b_metrics["request_type"]["accuracy"], type_acc),
    ("Request Macro-F1",
     b_metrics["request_type"]["macro_f1"], type_macro),
    ("Intent Micro-F1",
     b_metrics["intent"]["micro_f1"], intent_micro),
    ("Intent Macro-F1",
     b_metrics["intent"]["macro_f1"], intent_macro),
    ("Exact Match",
     b_metrics["intent"]["exact_match_accuracy"], intent_exact)
]

# =====================================
# 7. 결과 저장
# =====================================

joblib.dump(type_model, outputs["type"])
joblib.dump(intent_model, outputs["intent"])
joblib.dump(mlb, outputs["labels"])

metrics = {
    "model": "C_char_ngram_with_augmentation",
    "original_train_rows": len(train),
    "augmented_rows": len(augmented),
    "total_train_rows": len(train_aug),
    "validation_rows": len(val),
    "threshold": THRESHOLD,
    "augmentation": "one spacing removal or character swap",
    "request_type": {
        "accuracy": float(type_acc),
        "macro_f1": float(type_macro)
    },
    "intent": {
        "micro_f1": float(intent_micro),
        "macro_f1": float(intent_macro),
        "samples_f1": float(intent_samples),
        "exact_match_accuracy": float(intent_exact)
    }
}

with open(
    outputs["metrics"], "w", encoding="utf-8"
) as f:
    json.dump(
        metrics, f, ensure_ascii=False, indent=2
    )

augmented.to_csv(
    outputs["augmentation"],
    index=False,
    encoding="utf-8-sig"
)

review = val_specific[
    ["id", "text", "intent_labels"]
].copy()

review["predicted_labels"] = [
    to_label_string(row) for row in y_pred
]

review["exact_match"] = np.all(
    y_val == y_pred, axis=1
)

review.to_csv(
    outputs["predictions"],
    index=False,
    encoding="utf-8-sig"
)

# Model A/B와 동일한 형식의 Validation 요청 유형 예측 기록을 저장한다.
type_review = val[["id", "text", "request_type"]].copy()
type_review["predicted_type"] = type_pred
type_review["type_correct"] = (
    type_review["request_type"] == type_review["predicted_type"]
)
type_review.to_csv(
    outputs["type_predictions"],
    index=False,
    encoding="utf-8-sig"
)

# =====================================
# 8. 실행 결과 출력
# =====================================

print("\n========== MODEL C ==========")
print("원본 Train:", len(train))
print("증강 문장:", len(augmented))
print("실제 학습 문장:", len(train_aug))
print("Validation:", len(val))

print("\n[증강 방식별 개수]")
print(
    augmented["augmentation_type"]
    .value_counts().to_string()
    if len(augmented) else "증강 없음"
)

print("\n[증강 문장 예시]")
for _, row in augmented.head(5).iterrows():
    original_id = row["id"].replace("_AUG", "")
    original = train.loc[
        train["id"] == original_id, "text"
    ].iloc[0]

    print("원본:", original)
    print("변형:", row["text"])
    print()

print("\n[1. 요청 유형]")
print(f"Accuracy: {type_acc:.4f}")
print(f"Macro-F1: {type_macro:.4f}")

print("\n[2. 분석 목적]")
print(f"Micro-F1: {intent_micro:.4f}")
print(f"Macro-F1: {intent_macro:.4f}")
print(f"Samples-F1: {intent_samples:.4f}")
print(f"Exact Match: {intent_exact:.4f}")

print("\n[라벨별 성능]")
print(classification_report(
    y_val, y_pred,
    target_names=LABELS,
    zero_division=0
))

print("\n========== MODEL B vs C ==========")
print(f"{'Metric':<22}{'B':>10}{'C':>10}{'C-B':>10}")

for name, b, c in comparisons:
    print(
        f"{name:<22}"
        f"{b:>10.4f}"
        f"{c:>10.4f}"
        f"{c-b:>+10.4f}"
    )

print("\n모델 C 및 결과 저장 완료!")
print("================================")

