
from pathlib import Path
import json
import re
import unicodedata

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

BASE = Path(__file__).resolve().parent.parent

TRAIN_FILE = BASE / "data" / "train_balanced.csv"
VAL_FILE = BASE / "data" / "val_balanced.csv"

MODEL_DIR = BASE / "models"
RESULT_DIR = BASE / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

LABELS = [
    "DEG", "COEXPRESSION", "DISEASE_GENE",
    "COMPOUND_TARGET", "PPI", "ENRICHMENT",
    "DOCKING", "MD", "STRUCTURE_VIS"
]

TYPES = [
    "SPECIFIC_TASK",
    "BROAD_GOAL",
    "NEEDS_CLARIFICATION",
    "OUT_OF_SCOPE"
]

# STEP 16과 동일한 토큰화 방식
TOKEN_PATTERN = re.compile(
    r"[가-힣]+|[a-z0-9]+(?:[-_./][a-z0-9]+)*",
    flags=re.IGNORECASE
)

def tokenize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()
    return TOKEN_PATTERN.findall(text)


def make_vectorizer():
    return TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 1)
    )


def split_labels(value):
    if not value:
        return []
    return value.split("|")


# ---------------------------------------
# 1. 데이터 로드
# ---------------------------------------

train = pd.read_csv(TRAIN_FILE, dtype=str).fillna("")
val = pd.read_csv(VAL_FILE, dtype=str).fillna("")

print("\n========== MODEL A ==========")
print("Train:", len(train))
print("Validation:", len(val))

assert len(train) == 352
assert len(val) == 98

assert set(train["request_type"]).issubset(TYPES)
assert set(val["request_type"]).issubset(TYPES)

# ---------------------------------------
# 2. 요청 유형 분류 (4-class)
# ---------------------------------------

type_model = Pipeline([
    ("tfidf", make_vectorizer()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

type_model.fit(
    train["text"],
    train["request_type"]
)

type_pred = type_model.predict(val["text"])

type_accuracy = accuracy_score(
    val["request_type"], type_pred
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

# ---------------------------------------
# 3. 분석 목적 분류 (Multi-label)
# ---------------------------------------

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
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    ))
])

intent_model.fit(
    train_specific["text"],
    y_train
)

probabilities = intent_model.predict_proba(
    val_specific["text"]
)

# 모든 라벨에 동일한 고정 임계값 적용
threshold = 0.5
y_pred = (probabilities >= threshold).astype(int)

intent_micro_f1 = f1_score(
    y_val, y_pred,
    average="micro",
    zero_division=0
)

intent_macro_f1 = f1_score(
    y_val, y_pred,
    average="macro",
    zero_division=0
)

intent_samples_f1 = f1_score(
    y_val, y_pred,
    average="samples",
    zero_division=0
)

intent_exact_accuracy = accuracy_score(
    y_val, y_pred
)

print("\n[2. 분석 목적 다중 라벨 분류]")
print("평가 문장:", len(val_specific))
print(f"Micro-F1: {intent_micro_f1:.4f}")
print(f"Macro-F1: {intent_macro_f1:.4f}")
print(f"Samples-F1: {intent_samples_f1:.4f}")
print(f"Exact Match Accuracy: {intent_exact_accuracy:.4f}")

print("\n[라벨별 성능]")
print(classification_report(
    y_val,
    y_pred,
    target_names=LABELS,
    zero_division=0
))

# ---------------------------------------
# 4. 오분류 결과 저장
# ---------------------------------------

def predicted_labels(binary_row):
    return "|".join(
        label
        for label, active
        in zip(LABELS, binary_row)
        if active
    )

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
    predicted_labels(row) for row in y_pred
]

intent_review["exact_match"] = np.all(
    y_val == y_pred, axis=1
)

# ---------------------------------------
# 5. 기존 출력 파일 보호
# ---------------------------------------

outputs = [
    MODEL_DIR / "model_A_type.joblib",
    MODEL_DIR / "model_A_intent.joblib",
    MODEL_DIR / "model_A_labels.joblib",
    RESULT_DIR / "model_A_metrics.json",
    RESULT_DIR / "model_A_type_predictions.csv",
    RESULT_DIR / "model_A_intent_predictions.csv"
]

existing_outputs = [p for p in outputs if p.exists()]

if existing_outputs:
    raise FileExistsError(
        "기존 출력 파일이 있어:\n"
        + "\n".join(str(p) for p in existing_outputs)
    )

# ---------------------------------------
# 6. 모델과 결과 저장
# ---------------------------------------

joblib.dump(type_model, outputs[0])
joblib.dump(intent_model, outputs[1])
joblib.dump(mlb, outputs[2])

metrics = {
    "model": "A_word_tfidf_logistic_regression",
    "train_rows": len(train),
    "validation_rows": len(val),
    "intent_validation_rows": len(val_specific),
    "threshold": threshold,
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

with open(outputs[3], "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

type_review.to_csv(
    outputs[4], index=False, encoding="utf-8-sig"
)

intent_review.to_csv(
    outputs[5], index=False, encoding="utf-8-sig"
)

print("\n[저장 결과]")
for path in outputs:
    print(path)

print("\nMODEL A 학습 완료!")
print("================================")
