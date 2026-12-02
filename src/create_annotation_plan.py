
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent

SOURCE = BASE / "data" / "annotations_pilot80_reviewed.xlsx"
OUTPUT = BASE / "data" / "annotation_plan.xlsx"

if not SOURCE.exists():
    raise FileNotFoundError(f"파일 없음: {SOURCE}")

if OUTPUT.exists():
    raise FileExistsError(
        f"기존 계획표 보호를 위해 중단: {OUTPUT}"
    )

existing = pd.read_excel(
    SOURCE, dtype=str
).fillna("")

if len(existing) != 80:
    raise ValueError("기존 데이터가 80개인지 확인해줘.")

labels = [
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

# 함께 요청하기 자연스러운 분석 목적 조합
multi_pairs = [
    "DEG|COEXPRESSION",
    "DEG|ENRICHMENT",
    "DEG|PPI",
    "COEXPRESSION|ENRICHMENT",
    "COEXPRESSION|PPI",
    "DISEASE_GENE|PPI",
    "DISEASE_GENE|ENRICHMENT",
    "DISEASE_GENE|COMPOUND_TARGET",
    "COMPOUND_TARGET|PPI",
    "COMPOUND_TARGET|DOCKING",
    "PPI|ENRICHMENT",
    "PPI|STRUCTURE_VIS",
    "DOCKING|MD",
    "DOCKING|STRUCTURE_VIS",
    "MD|STRUCTURE_VIS"
]

rows = []

def add_plan(request_type, labels_value, count):
    for _ in range(count):
        number = 81 + len(rows)

        rows.append({
            "id": f"Q{number:03d}",
            "text": "",
            "request_type": request_type,
            "intent_labels": labels_value,
            "scenario_group": "",
            "review_status": "pending",
            "notes": ""
        })

# 단일 목적: 9개 라벨 × 25개
for label in labels:
    add_plan("SPECIFIC_TASK", label, 25)

# 복합 목적: 15개 조합 × 5개
for pair in multi_pairs:
    add_plan("SPECIFIC_TASK", pair, 5)

# 기타 요청 유형
add_plan("BROAD_GOAL", "", 20)
add_plan("NEEDS_CLARIFICATION", "", 25)
add_plan("OUT_OF_SCOPE", "", 25)

assert len(rows) == 370

plan = pd.DataFrame(rows)

# 기존 데이터는 별도 시트에 보존
with pd.ExcelWriter(
    OUTPUT, engine="openpyxl"
) as writer:

    existing.to_excel(
        writer,
        sheet_name="existing_80",
        index=False
    )

    plan.to_excel(
        writer,
        sheet_name="new_370",
        index=False
    )

print("데이터 작성 계획표 생성 완료!")
print("기존 데이터:", len(existing))
print("추가 작성 계획:", len(plan))
print("전체 목표:", len(existing) + len(plan))
print("저장 위치:", OUTPUT)
