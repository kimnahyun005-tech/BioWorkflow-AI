
from pathlib import Path
from collections import Counter
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "annotations_pilot80.xlsx"
LABEL_FILE = BASE_DIR / "configs" / "labels.json"

with open(LABEL_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

valid_labels = set(config["intent_labels"])
valid_types = set(config["request_types"])

df = pd.read_excel(DATA_FILE, dtype=str).fillna("")

required_columns = [
    "id", "text", "request_type",
    "intent_labels", "scenario_group", "review_status"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"누락된 컬럼: {missing}")

errors = []
label_counts = Counter()

# ID 중복 검사
if df["id"].duplicated().any():
    errors.append("중복 ID가 존재함")

# 문장 중복 검사 (공백 제거 후 비교)
normalized = (
    df["text"]
    .str.replace(r"\s+", "", regex=True)
    .str.lower()
)

if normalized.duplicated().any():
    errors.append("중복 가능성이 있는 문장이 존재함")

# 각 문장의 정답 라벨 검사
for i, row in df.iterrows():
    row_id = row["id"]
    text = row["text"].strip()
    request_type = row["request_type"]
    labels = [
        x.strip()
        for x in row["intent_labels"].split("|")
        if x.strip()
    ]

    if not text:
        errors.append(f"{row_id}: 빈 문장")

    if not row["scenario_group"].strip():
        errors.append(f"{row_id}: scenario_group 누락")

    if request_type not in valid_types:
        errors.append(f"{row_id}: 잘못된 요청 유형")

    for label in labels:
        if label not in valid_labels:
            errors.append(f"{row_id}: 잘못된 라벨 {label}")
        else:
            label_counts[label] += 1

    if len(labels) != len(set(labels)):
        errors.append(f"{row_id}: 중복 라벨")

    if request_type == "SPECIFIC_TASK" and not labels:
        errors.append(f"{row_id}: 분석 목적 라벨 누락")

    if request_type != "SPECIFIC_TASK" and labels:
        errors.append(f"{row_id}: 요청 유형과 라벨 기준 확인 필요")

print("\n========== 데이터셋 검증 ==========")
print(f"전체 문장 수: {len(df)}")

print("\n[요청 유형별 데이터]")
print(df["request_type"].value_counts().to_string())

print("\n[분석 목적별 데이터]")
for label in config["intent_labels"]:
    print(f"{label:20s}: {label_counts[label]}개")

print("\n[검증 결과]")
if errors:
    for error in errors:
        print(f"[확인 필요] {error}")
else:
    print("형식 및 기본 라벨 검증 통과!")

print("==================================")
