
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# ========================================
# 1. 경로 및 설정
# ========================================

BASE = Path(__file__).resolve().parent.parent

TRAIN_FILE = BASE / "data" / "train_balanced.csv"
VAL_FILE = BASE / "data" / "val_balanced.csv"

MODEL_DIR = BASE / "models"
RESULT_DIR = BASE / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = [
    "DEG",
    "COEXPRESSION",
    "DISEASE_GENE",
    "COMPOUND_TARGET",
    "PPI",
    "ENRICHMENT",
    "DOCKING",
    "MD",
    "STRUCTURE_VIS"
]

TYPES = [
    "SPECIFIC_TASK",
    "BROAD_GOAL",
    "NEEDS_CLARIFICATION",
    "OUT_OF_SCOPE"
]

THRESHOLD = 0.5

# ========================================
# 2. 특징 추출 및 분류기 정의
# ========================================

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
        random_state=42
    )


def split_labels(value):
    if not value:
        return []
    return value.split("|")


def predicted_labels(binary_row):
    return "|".join(
        label
        for label, active in zip(LABELS, binary_row)
        if active
    )


# ========================================
# 3. 데이터 불러오기
# ========================================

train = pd.read_csv(
    TRAIN_FILE, dtype=str
).fillna("")

val = pd.read_csv(
    VAL_FILE, dtype=str
).fillna("")

print("\n========== MODEL B ==========")
print("Train:", len(train))
print("Validation:", len(val))

if len(train) != 352 or len(val) != 98:
    raise ValueError(
        "기존 Model A와 데이터 개수가 달라."
    )

if set(train["scenario_group"]) & set(val["scenario_group"]):
    raise ValueError(
        "Train과 Validation의 시나리오 그룹이 겹쳐."
    )

# ========================================
# 4. 요청 유형 분류
# ========================================

type_model = Pipeline([
    ("tfidf", make_vectorizer()),
    ("classifier", make_classifier())
])

type_model.fit(
    train["text"],
    train["request_type"]
)

type_pred = type_model.predict(val["text"])

type_accuracy = accuracy_score(
    val["request_type"],
    type_pred
)

type_macro_f1 = f1_score(
    val["request_type"],
    type_pred,
    labels=TYPES,
    average="macro",
    zero_division=0
)

print("\n[1. 요청 유형 분류]")
print(f"Accuracy: {type_accuracy:.4f}")
print(f"Macro-F1: {type_macro_f1:.4f}")

print(classification_report(
    val["request_type"],
    type_pred,
    labels=TYPES,
    zero_division=0
))

# ========================================
# 5. 분석 목적 다중 라벨 분류
# ========================================

train_specific = train[
    train["request_type"] == "SPECIFIC_TASK"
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
    train_specific["text"],
    y_train
)

probabilities = intent_model.predict_proba(
    val_specific["text"]
)

y_pred = (
    probabilities >= THRESHOLD
).astype(int)

intent_micro_f1 = f1_score(
    y_val,
    y_pred,
    average="micro",
    zero_division=0
)

intent_macro_f1 = f1_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

intent_samples_f1 = f1_score(
    y_val,
    y_pred,
    average="samples",
    zero_division=0
)

intent_exact_accuracy = accuracy_score(
    y_val,
    y_pred
)

print("\n[2. 분석 목적 다중 라벨 분류]")
print("평가 문장:", len(val_specific))
print(f"Micro-F1: {intent_micro_f1:.4f}")
print(f"Macro-F1: {intent_macro_f1:.4f}")
print(f"Samples-F1: {intent_samples_f1:.4f}")
print(
    f"Exact Match Accuracy: "
    f"{intent_exact_accuracy:.4f}"
)

print("\n[라벨별 성능]")
print(classification_report(
    y_val,
    y_pred,
    target_names=LABELS,
    zero_division=0
))

# ========================================
# 6. 예측 결과 정리
# ========================================

type_review = val[
    ["id", "text", "request_type"]
].copy()

type_review["predicted_type"] = type_pred

type_review["type_correct"] = (
    type_review["request_type"]
    == type_review["predicted_type"]
)

intent_review = val_specific[
    ["id", "text", "intent_labels"]
].copy()

intent_review["predicted_labels"] = [
    predicted_labels(row)
    for row in y_pred
]

intent_review["exact_match"] = np.all(
    y_val == y_pred,
    axis=1
)

# ========================================
# 7. 저장할 파일 정의
# ========================================

outputs = [
    MODEL_DIR / "model_B_type.joblib",
    MODEL_DIR / "model_B_intent.joblib",
    MODEL_DIR / "model_B_labels.joblib",
    RESULT_DIR / "model_B_metrics.json",
    RESULT_DIR / "model_B_type_predictions.csv",
    RESULT_DIR / "model_B_intent_predictions.csv"
]

existing = [p for p in outputs if p.exists()]

if existing:
    raise FileExistsError(
        "기존 파일 보호를 위해 중단:\n"
        + "\n".join(map(str, existing))
    )

# ========================================
# 8. 모델 저장
# ========================================

joblib.dump(type_model, outputs[0])
joblib.dump(intent_model, outputs[1])
joblib.dump(mlb, outputs[2])

metrics = {
    "model": "B_char_ngram_tfidf_logistic_regression",
    "ngram_range": [2, 4],
    "train_rows": len(train),
    "validation_rows": len(val),
    "intent_validation_rows": len(val_specific),
    "threshold": THRESHOLD,
    "request_type": {
        "accuracy": float(type_accuracy),
        "macro_f1": float(type_macro_f1)
    },
    "intent": {
        "micro_f1": float(intent_micro_f1),
        "macro_f1": float(intent_macro_f1),
        "samples_f1": float(intent_samples_f1),
        "exact_match_accuracy": float(intent_exact_accuracy)
    }
}

with open(
    outputs[3], "w", encoding="utf-8"
) as f:
    json.dump(
        metrics,
        f,
        ensure_ascii=False,
        indent=2
    )

type_review.to_csv(
    outputs[4],
    index=False,
    encoding="utf-8-sig"
)

intent_review.to_csv(
    outputs[5],
    index=False,
    encoding="utf-8-sig"
)

print("\n[모델 B 저장 완료]")
for path in outputs:
    print(path)

# ========================================
# 9. 모델 A와 성능 비교
# ========================================

A_METRICS = RESULT_DIR / "model_A_metrics.json"

if A_METRICS.exists():
    with open(
        A_METRICS, "r", encoding="utf-8"
    ) as f:
        a = json.load(f)

    print("\n========== MODEL A vs B ==========")

    comparisons = [
        (
            "Request Accuracy",
            a["request_type"]["accuracy"],
            type_accuracy
        ),
        (
            "Request Macro-F1",
            a["request_type"]["macro_f1"],
            type_macro_f1
        ),
        (
            "Intent Micro-F1",
            a["intent"]["micro_f1"],
            intent_micro_f1
        ),
        (
            "Intent Macro-F1",
            a["intent"]["macro_f1"],
            intent_macro_f1
        ),
        (
            "Exact Match",
            a["intent"]["exact_match_accuracy"],
            intent_exact_accuracy
        )
    ]

    print(
        f"{'Metric':<22}"
        f"{'A':>10}"
        f"{'B':>10}"
        f"{'B-A':>10}"
    )

    for name, av, bv in comparisons:
        print(
            f"{name:<22}"
            f"{av:>10.4f}"
            f"{bv:>10.4f}"
            f"{bv-av:>+10.4f}"
        )

print("\nMODEL B 학습 완료!")
print("================================")
