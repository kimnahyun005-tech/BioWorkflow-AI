
from pathlib import Path
from collections import Counter
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

BASE = Path(__file__).resolve().parent.parent

SOURCE = BASE / "data" / "annotation_drafts_450_수정본.xlsx"
TRAIN_FILE = BASE / "data" / "train_balanced.csv"
VAL_FILE = BASE / "data" / "val_balanced.csv"

LABELS = [
    "DEG", "COEXPRESSION", "DISEASE_GENE",
    "COMPOUND_TARGET", "PPI", "ENRICHMENT",
    "DOCKING", "MD", "STRUCTURE_VIS"
]

TYPES = [
    "SPECIFIC_TASK", "BROAD_GOAL",
    "NEEDS_CLARIFICATION", "OUT_OF_SCOPE"
]

df = pd.read_excel(
    SOURCE, sheet_name="all_450", dtype=str
).fillna("")

# --------------------------------
# 1. 기본 검증
# --------------------------------

required = [
    "id", "text", "request_type",
    "intent_labels", "scenario_group"
]

for col in required:
    if col not in df.columns:
        raise ValueError(f"컬럼 누락: {col}")

if len(df) != 450:
    raise ValueError(f"450개 예상, 실제 {len(df)}개")

if df["id"].duplicated().any():
    raise ValueError("중복된 ID가 있어.")

for col in ["text", "request_type", "scenario_group"]:
    if df[col].str.strip().eq("").any():
        raise ValueError(f"빈 값이 있어: {col}")

for _, row in df.iterrows():
    request_type = row["request_type"]
    labels = row["intent_labels"]

    if request_type not in TYPES:
        raise ValueError(f"알 수 없는 요청 유형: {row['id']}")

    if request_type == "SPECIFIC_TASK":
        parts = labels.split("|")
        if not labels or any(x not in LABELS for x in parts):
            raise ValueError(f"라벨 오류: {row['id']}")
    elif labels:
        raise ValueError(f"불필요한 라벨: {row['id']}")

# --------------------------------
# 2. 그룹 분할 후보 탐색
# --------------------------------

def label_counter(data):
    counts = Counter()
    for value in data["intent_labels"]:
        for label in value.split("|"):
            if label:
                counts[label] += 1
    return counts

total_labels = label_counter(df)
total_types = Counter(df["request_type"])

splitter = GroupShuffleSplit(
    n_splits=3000,
    test_size=0.2,
    random_state=42
)

best = None
best_score = float("inf")

for train_idx, val_idx in splitter.split(
    df, groups=df["scenario_group"]
):
    train = df.iloc[train_idx]
    val = df.iloc[val_idx]

    train_labels = label_counter(train)
    val_labels = label_counter(val)

    # 모든 라벨과 요청 유형이 양쪽에 있어야 함
    if any(
        train_labels[x] == 0 or val_labels[x] == 0
        for x in LABELS
    ):
        continue
   
    # Validation의 각 분석 목적은 최소 6개 이상
    if any(val_labels[x] < 6 for x in LABELS):
        continue

    if any(
        x not in set(train["request_type"])
        or x not in set(val["request_type"])
        for x in TYPES
    ):
        continue

    # 적은 수의 요청 유형도 Validation에 최소 4개 확보
    minor_types = [
        "BROAD_GOAL",
        "NEEDS_CLARIFICATION",
        "OUT_OF_SCOPE"
    ]

    if any(
        (val["request_type"] == x).sum() < 4
        for x in minor_types
    ):
        continue
    
    # 전체 비율에 가까운 분할 선택
    score = abs(len(val) / len(df) - 0.2) * 4

    for label in LABELS:
        overall = total_labels[label] / len(df)
        observed = val_labels[label] / len(val)
        score += abs(overall - observed)

    for request_type in TYPES:
        overall = total_types[request_type] / len(df)
        observed = (
            (val["request_type"] == request_type).mean()
        )
        score += abs(overall - observed)

    if score < best_score:
        best_score = score
        best = (train_idx, val_idx)

if best is None:
    raise RuntimeError("조건을 만족하는 분할을 찾지 못했어.")

train = df.iloc[best[0]].copy()
val = df.iloc[best[1]].copy()

# --------------------------------
# 3. 데이터 누출 검증
# --------------------------------

overlap = (
    set(train["scenario_group"])
    & set(val["scenario_group"])
)

if overlap:
    raise RuntimeError(
        f"시나리오 그룹 중복 발생: {overlap}"
    )

# --------------------------------
# 4. 저장
# --------------------------------

if TRAIN_FILE.exists() or VAL_FILE.exists():
    raise FileExistsError(
        "train.csv 또는 val.csv가 이미 있어. "
        "기존 파일을 확인해줘."
    )

train.to_csv(TRAIN_FILE, index=False, encoding="utf-8-sig")
val.to_csv(VAL_FILE, index=False, encoding="utf-8-sig")

print("\n========== 데이터 분할 결과 ==========")
print(f"전체 데이터: {len(df)}개")
print(f"Train: {len(train)}개")
print(f"Validation: {len(val)}개")
print(f"Train 비율: {len(train)/len(df):.1%}")
print(f"Validation 비율: {len(val)/len(df):.1%}")
print(f"겹치는 시나리오 그룹: {len(overlap)}개")

print("\n[Train 라벨 분포]")
print(dict(label_counter(train)))

print("\n[Validation 라벨 분포]")
print(dict(label_counter(val)))

print("\n[Train 요청 유형]")
print(train["request_type"].value_counts().to_string())

print("\n[Validation 요청 유형]")
print(val["request_type"].value_counts().to_string())

print("\n저장 완료:")
print(TRAIN_FILE)
print(VAL_FILE)
print("=====================================")
