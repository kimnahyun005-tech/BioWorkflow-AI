
from pathlib import Path
import pandas as pd

# 프로젝트 경로
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

OUTPUT = DATA_DIR / "annotations.xlsx"

# 초기 라벨링 예시 데이터
samples = [
    # 단일 분석 목적
    ("암 조직과 정상 조직의 유전자 발현 차이를 알고 싶어",
     "SPECIFIC_TASK", "DEG"),

    ("발현 패턴이 비슷한 유전자들을 그룹으로 묶고 싶어",
     "SPECIFIC_TASK", "COEXPRESSION"),

    ("TNBC와 관련된 유전자들을 찾아보고 싶어",
     "SPECIFIC_TASK", "DISEASE_GENE"),

    ("Nomilin이 어떤 단백질을 표적으로 하는지 알고 싶어",
     "SPECIFIC_TASK", "COMPOUND_TARGET"),

    ("단백질끼리 어떤 상호작용을 하는지 확인하고 싶어",
     "SPECIFIC_TASK", "PPI"),

    ("이 유전자들이 어떤 신호 전달 경로와 관련 있는지 알고 싶어",
     "SPECIFIC_TASK", "ENRICHMENT"),

    ("약물이 단백질의 어느 위치에 결합하는지 예측하고 싶어",
     "SPECIFIC_TASK", "DOCKING"),

    ("시간에 따른 단백질과 약물 복합체의 움직임을 분석하고 싶어",
     "SPECIFIC_TASK", "MD"),

    ("PDB 파일에 있는 단백질을 3차원으로 보고 싶어",
     "SPECIFIC_TASK", "STRUCTURE_VIS"),

    # 복합 분석 목적
    ("약물의 결합 위치와 시간에 따른 구조 안정성을 분석하고 싶어",
     "SPECIFIC_TASK", "DOCKING|MD"),

    ("단백질 상호작용 네트워크와 관련 신호 경로를 분석하고 싶어",
     "SPECIFIC_TASK", "PPI|ENRICHMENT"),

    ("유전자 발현 차이를 분석하고 공동발현 모듈도 찾고 싶어",
     "SPECIFIC_TASK", "DEG|COEXPRESSION"),

    # 부정 및 완료 표현
    ("도킹은 이미 끝났고 MD 시뮬레이션만 하고 싶어",
     "SPECIFIC_TASK", "MD"),

    ("분자 도킹은 하지 말고 단백질 구조만 시각화하고 싶어",
     "SPECIFIC_TASK", "STRUCTURE_VIS"),

    # 오타 및 띄어쓰기 오류
    ("약물이 단백질 어디 붙는지 게산하고시퍼",
     "SPECIFIC_TASK", "DOCKING"),

    ("단백질끼리상호작용하는지알고싶어",
     "SPECIFIC_TASK", "PPI"),

    # 전체 연구 목적
    ("TNBC에 효과가 있을 만한 후보 약물을 처음부터 탐색하고 싶어",
     "BROAD_GOAL", ""),

    # 모호한 요청
    ("단백질 분석하려는데 뭐부터 해야 해?",
     "NEEDS_CLARIFICATION", ""),

    # 지원하지 않는 요청
    ("현미경 이미지에서 암세포를 자동으로 검출하고 싶어",
     "OUT_OF_SCOPE", "")
]

rows = []

for i, (text, request_type, labels) in enumerate(samples, 1):
    rows.append({
        "id": f"Q{i:03d}",
        "text": text,
        "request_type": request_type,
        "intent_labels": labels,
        "scenario_group": f"G{i:03d}",
        "review_status": "draft"
    })

df = pd.DataFrame(rows)

# 기존 작성 파일 보호
if OUTPUT.exists():
    raise SystemExit(
        f"이미 파일이 존재해: {OUTPUT}\n"
        "기존 내용을 보호하기 위해 덮어쓰지 않았어."
    )

df.to_excel(OUTPUT, index=False)

print(f"데이터셋 생성 완료: {OUTPUT}")
print(f"전체 문장 수: {len(df)}")
print(f"컬럼: {list(df.columns)}")
