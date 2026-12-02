
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
VAL = BASE / "data" / "val_balanced.csv"
RESULTS = BASE / "results"

OUTPUT_ALL = RESULTS / "error_analysis_all.csv"
OUTPUT_10 = RESULTS / "error_review10.csv"

# 기존 결과 파일 보호
for path in [OUTPUT_ALL, OUTPUT_10]:
    if path.exists():
        raise FileExistsError(f"이미 존재하는 파일: {path}")

val = pd.read_csv(VAL, dtype=str).fillna("")
df = val[
    val["request_type"] == "SPECIFIC_TASK"
].copy()

def label_set(value):
    return set(x.strip() for x in value.split("|") if x.strip())

# A/B/C가 동일한 문장을 평가했는지 확인
for model in ["A", "B", "C"]:
    path = RESULTS / f"model_{model}_intent_predictions.csv"
    pred = pd.read_csv(path, dtype=str).fillna("")

    if pred["id"].duplicated().any():
        raise ValueError(f"{model}: 예측 ID 중복")

    if set(pred["id"]) != set(df["id"]):
        raise ValueError(f"{model}: 평가 데이터 ID 불일치")

    gold_map = pred.set_index("id")["intent_labels"]
    for _, row in df.iterrows():
        if label_set(gold_map[row["id"]]) != label_set(row["intent_labels"]):
            raise ValueError(f"{model}: 정답 불일치 - {row['id']}")

    predictions = pred.set_index("id")["predicted_labels"]

    df[f"{model}_pred"] = df["id"].map(predictions)

    df[f"{model}_correct"] = df.apply(
        lambda row: (
            label_set(row["intent_labels"])
            == label_set(row[f"{model}_pred"])
        ),
        axis=1
    )

# 모델별 오류 상태 구분
def classify(row):
    a = row["A_correct"]
    b = row["B_correct"]
    c = row["C_correct"]

    if not a and not b and not c:
        return "세 모델 모두 오답"
    if not b and c:
        return "B 오답, C 정답"
    if a and not c:
        return "A 정답, C 오답"
    if b and not c:
        return "B 정답, C 오답"
    if not c:
        return "C 오답"
    return "A 또는 B 오답"

df["error_category"] = df.apply(classify, axis=1)

# 하나 이상의 모델이 잘못 예측한 문장
errors = df[
    ~(
        df["A_correct"]
        & df["B_correct"]
        & df["C_correct"]
    )
].copy()

priority = {
    "세 모델 모두 오답": 0,
    "B 오답, C 정답": 1,
    "A 정답, C 오답": 2,
    "B 정답, C 오답": 3,
    "C 오답": 4,
    "A 또는 B 오답": 5
}

errors["priority"] = (
    errors["error_category"].map(priority)
)

errors = errors.sort_values(["priority", "id"])

# 우선 서로 다른 시나리오에서 10개 추출
review = errors.drop_duplicates(
    subset=["scenario_group"]
).head(10).copy()

# 서로 다른 그룹이 10개 미만이면 남은 오류로 보충
if len(review) < 10:
    remaining = errors[
        ~errors["id"].isin(review["id"])
    ]
    review = pd.concat(
        [review, remaining.head(10 - len(review))],
        ignore_index=True
    )

review["review_note"] = ""

columns = [
    "id", "text", "intent_labels",
    "A_pred", "B_pred", "C_pred",
    "error_category", "scenario_group"
]

errors[columns].to_csv(
    OUTPUT_ALL, index=False, encoding="utf-8-sig"
)

review[columns + ["review_note"]].to_csv(
    OUTPUT_10, index=False, encoding="utf-8-sig"
)

print("\n========== 오분류 분석 ==========")
print("평가 문장:", len(df))

for model in ["A", "B", "C"]:
    correct = int(df[f"{model}_correct"].sum())
    print(
        f"모델 {model}: 정답 {correct}개, "
        f"오답 {len(df)-correct}개"
    )

print("하나 이상의 모델이 틀린 문장:", len(errors))

print("\n[오류 유형별 분포]")
print(errors["error_category"].value_counts())

print("\n[검토할 사례 10개]")
print(
    review[
        ["id", "intent_labels", "A_pred",
         "B_pred", "C_pred", "error_category"]
    ].to_string(index=False)
)

print("\n저장 완료:")
print(OUTPUT_ALL)
print(OUTPUT_10)
print("================================")
