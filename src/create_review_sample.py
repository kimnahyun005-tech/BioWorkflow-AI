
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent

SOURCE = BASE / "data" / "annotation_drafts_450.xlsx"
OUTPUT = BASE / "results" / "annotation_review_sample.xlsx"

df = pd.read_excel(
    SOURCE,
    sheet_name="all_450",
    dtype=str
).fillna("")

if len(df) != 450:
    raise ValueError(f"예상 데이터 450개, 실제 {len(df)}개")

# 단일 목적과 복합 목적 분리
specific = df[df["request_type"] == "SPECIFIC_TASK"].copy()

label_count = specific["intent_labels"].apply(
    lambda x: len(x.split("|"))
)

single = specific[label_count == 1]
multi = specific[label_count > 1]

samples = []

def sample_by_label(data, n):
    for label, group in data.groupby("intent_labels"):
        # 동일 시나리오의 표현 변형은 1개만 우선 선택
        representatives = (
            group.groupby("scenario_group", group_keys=False)
            .sample(n=1, random_state=42)
        )

        selected = representatives.sample(
            n=min(n, len(representatives)),
            random_state=42
        )

        samples.append(selected)

# 단일 목적: 9개 라벨에서 각 2개
sample_by_label(single, 2)

# 복합 목적: 라벨 조합별 2개
sample_by_label(multi, 2)

# 나머지 요청 유형
for request_type in [
    "BROAD_GOAL",
    "NEEDS_CLARIFICATION",
    "OUT_OF_SCOPE"
]:
    group = df[df["request_type"] == request_type]

    selected = group.sample(
        n=min(5, len(group)),
        random_state=42
    )

    samples.append(selected)

review = pd.concat(samples, ignore_index=True)

review = review.drop_duplicates(subset=["id"])
review = review.sort_values("id")

# 사람이 직접 작성할 검토 컬럼
review["review_decision"] = ""
review["corrected_label"] = ""
review["review_note"] = ""

OUTPUT.parent.mkdir(exist_ok=True)

if OUTPUT.exists():
    raise FileExistsError(
        f"기존 검토 파일을 보호하기 위해 중단: {OUTPUT}"
    )

review.to_excel(OUTPUT, index=False)

print("\n========== 정답 검토 샘플 ==========")
print(f"전체 데이터: {len(df)}개")
print(f"검토 샘플: {len(review)}개")
print(f"저장 위치: {OUTPUT}")
print("==================================")
