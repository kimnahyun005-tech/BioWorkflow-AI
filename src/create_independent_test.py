
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "data" / "independent_test_50.xlsx"

if OUTPUT.exists():
    raise FileExistsError(
        f"기존 파일을 보호하기 위해 중단: {OUTPUT}"
    )

# 테스트 문장 50개를 기록할 빈 양식
rows = []

for i in range(1, 51):
    rows.append({
        "id": f"T{i:03d}",
        "text": "",
        "request_type": "",
        "intent_labels": "",
        "scenario_group": f"TEST_{i:03d}",
        "review_status": "pending",
        "notes": ""
    })

test_df = pd.DataFrame(rows)

# 유형별 목표 수
guide = pd.DataFrame([
    ["단일 분석 목적", 27],
    ["복합 분석 목적", 10],
    ["전체 연구 목적", 5],
    ["모호한 요청", 4],
    ["지원 범위 외", 4]
], columns=["category", "target_count"])

with pd.ExcelWriter(
    OUTPUT, engine="openpyxl"
) as writer:
    test_df.to_excel(
        writer,
        sheet_name="independent_test",
        index=False
    )
    guide.to_excel(
        writer,
        sheet_name="coverage_guide",
        index=False
    )

print("독립 테스트 데이터 양식 생성 완료!")
print(f"전체 테스트 문장 목표: {len(test_df)}개")
print(f"저장 위치: {OUTPUT}")
