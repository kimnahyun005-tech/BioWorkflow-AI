
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
SOURCE = BASE / "data" / "annotations.xlsx"
OUTPUT = BASE / "data" / "annotations_pilot80.xlsx"

df = pd.read_excel(SOURCE, dtype=str).fillna("")

if len(df) != 19:
    raise ValueError(
        f"원본이 예상한 19개가 아니라 {len(df)}개야. "
        "기존 데이터를 확인해줘."
    )

# 기존 문장과 의미가 같은 오타 문장은 같은 그룹으로 묶기
df.loc[df["id"] == "Q015", "scenario_group"] = "G007"
df.loc[df["id"] == "Q016", "scenario_group"] = "G005"

new_data = []

def add(text, request_type, labels="", group=None):
    if group is None:
        group = f"NEW_{len(new_data)+1:03d}"

    new_data.append({
        "text": text,
        "request_type": request_type,
        "intent_labels": labels,
        "scenario_group": group
    })

# ==========================================
# 1. 단일 분석 목적: 32개 추가
# ==========================================

single_examples = {
    "DEG": [
        "항암제 처리 전후 발현이 달라진 유전자를 찾고 싶어",
        "RNA-seq 데이터로 두 집단의 발현량 차이를 분석해줘",
        "대조군에 비해 실험군에서 증가한 유전자가 궁금해",
        "정상 세포와 암세포에서 차등발현 유전자를 검출하고 싶어"
    ],
    "COEXPRESSION": [
        "같이 발현되는 유전자들의 네트워크를 만들고 싶어",
        "유전자들의 발현 상관관계로 모듈을 나누고 싶어",
        "WGCNA로 유전자 군집을 분석하고 싶어",
        "발현 변화 양상이 비슷한 유전자 집합을 찾고 싶어"
    ],
    "DISEASE_GENE": [
        "폐암과 연관된 유전자를 조사하고 싶어",
        "특정 질병에 관련된 후보 유전자 목록이 필요해",
        "당뇨병 관련 유전자는 어디서 찾을 수 있을까",
        "유방암과 관련 있다고 보고된 유전자를 찾아줘"
    ],
    "COMPOUND_TARGET": [
        "이 천연물의 표적 단백질 후보를 알고 싶어",
        "화합물에 대한 기존 활성 실험 데이터를 찾고 싶어",
        "특정 물질이 작용할 가능성이 있는 표적을 예측하고 싶어",
        "신약 후보 물질과 관련된 단백질 목록을 조사해줘"
    ],
    "PPI": [
        "PPI 네트워크에서 허브 단백질을 찾고 싶어",
        "단백질 연결망에서 중심성이 높은 노드를 알고 싶어",
        "서로 기능적으로 연관된 단백질들의 네트워크를 보고 싶어"
    ],
    "ENRICHMENT": [
        "유전자 목록으로 GO 풍부도 분석을 하고 싶어",
        "선정한 유전자들이 어떤 KEGG 경로에 풍부한지 궁금해",
        "이 유전자 집합이 참여하는 생물학적 과정을 찾고 싶어",
        "세포 사멸 관련 경로가 유의하게 풍부한지 분석해줘"
    ],
    "DOCKING": [
        "리간드의 가능한 결합 포즈를 계산하고 싶어",
        "이 화합물의 도킹 점수를 구하고 싶어",
        "단백질 결합 포켓에 리간드가 어떻게 배치되는지 예측해줘"
    ],
    "MD": [
        "시뮬레이션 궤적으로 RMSD와 RMSF를 계산하고 싶어",
        "단백질 구조가 시간에 따라 어떻게 움직이는지 알고 싶어",
        "분자동역학으로 복합체의 구조 변화를 살펴보고 싶어"
    ],
    "STRUCTURE_VIS": [
        "단백질의 PDB 구조를 회전하면서 관찰하고 싶어",
        "리간드와 단백질을 3D로 시각화하고 싶어",
        "이미 확보한 단백질 구조 파일을 그림으로 보고 싶어"
    ]
}

for label, sentences in single_examples.items():
    for sentence in sentences:
        add(sentence, "SPECIFIC_TASK", label)

# ==========================================
# 2. 복합 분석 목적: 12개 추가
# ==========================================

multi_examples = [
    (
        "발현이 다른 유전자를 찾고 관련 경로도 분석하고 싶어",
        "DEG|ENRICHMENT"
    ),
    (
        "암 관련 유전자 후보를 수집하고 상호작용 네트워크도 분석해줘",
        "DISEASE_GENE|PPI"
    ),
    (
        "화합물의 표적 후보를 찾고 결합 위치도 예측하고 싶어",
        "COMPOUND_TARGET|DOCKING"
    ),
    (
        "공동발현 모듈을 찾은 뒤 관련 기능 경로를 분석하고 싶어",
        "COEXPRESSION|ENRICHMENT"
    ),
    (
        "단백질 네트워크의 허브를 찾고 그 단백질 구조도 보여줘",
        "PPI|STRUCTURE_VIS"
    ),
    (
        "차등발현 유전자를 검출하고 단백질 네트워크를 만들고 싶어",
        "DEG|PPI"
    ),
    (
        "약물의 결합 자세를 계산하고 3D로 보고 싶어",
        "DOCKING|STRUCTURE_VIS"
    ),
    (
        "MD를 수행하고 최종 구조를 시각화해줘",
        "MD|STRUCTURE_VIS"
    ),
    (
        "약물의 표적 단백질을 찾고 그 단백질들의 관계를 분석해줘",
        "COMPOUND_TARGET|PPI"
    ),
    (
        "결합 에너지도 계산하고 복합체의 움직임도 확인해줘",
        "DOCKING|MD"
    ),
    (
        "발현량이 달라진 유전자를 찾고 공동발현 분석도 진행해줘",
        "DEG|COEXPRESSION"
    ),
    (
        "단백질 간 연결 관계와 관련 신호전달 경로를 함께 분석해줘",
        "PPI|ENRICHMENT"
    )
]

for sentence, labels in multi_examples:
    add(sentence, "SPECIFIC_TASK", labels)

# ==========================================
# 3. 모호한 요청: 4개 추가
# ==========================================

ambiguous_examples = [
    "내 단백질을 분석하려고 하는데 어떻게 해야 해?",
    "이 결과가 괜찮은지 판단하고 싶어",
    "유전자 관련해서 뭔가 분석하고 싶어",
    "결합을 확인하고 싶은데 어떤 결합을 봐야 할지 모르겠어"
]

for sentence in ambiguous_examples:
    add(sentence, "NEEDS_CLARIFICATION")

# ==========================================
# 4. 지원 범위 외 요청: 4개 추가
# ==========================================

out_of_scope_examples = [
    "현미경 사진에서 세포를 자동 분할하고 싶어",
    "환자의 CT 영상을 이용해 암을 진단하고 싶어",
    "단백질 서열로 새로운 3D 구조를 예측하고 싶어",
    "단일세포 RNA-seq 데이터에서 세포 유형을 군집화하고 싶어"
]

for sentence in out_of_scope_examples:
    add(sentence, "OUT_OF_SCOPE")

# ==========================================
# 5. 전체 연구 목적: 9개 추가
# ==========================================

broad_examples = [
    "새로운 항암제 후보를 발굴하려면 어떤 분석부터 해야 할까?",
    "천연물의 항암 가능성을 계산적으로 검토하고 싶어",
    "질병과 관련된 치료 표적을 처음부터 탐색하고 싶어",
    "어떤 약물이 암 치료 후보로 적합할지 연구하고 싶어",
    "단백질 표적 발굴부터 검증까지 연구 계획을 세우고 싶어",
    "네트워크 약리학 연구를 처음부터 진행하고 싶어",
    "신약 개발 과정에서 어떤 계산 분석이 필요한지 알고 싶어",
    "천연 화합물의 가능한 작용 기전을 연구하려고 해",
    "질병 관련 후보 표적을 선별하고 후속 분석을 계획하고 싶어"
]

for sentence in broad_examples:
    add(sentence, "BROAD_GOAL")

# ==========================================
# 6. 데이터 병합 및 저장
# ==========================================

assert len(new_data) == 61, (
    f"추가 데이터 수 오류: {len(new_data)}"
)

start_id = len(df) + 1

for i, item in enumerate(new_data, start_id):
    item["id"] = f"Q{i:03d}"
    item["review_status"] = "draft"

expanded = pd.concat(
    [df, pd.DataFrame(new_data)],
    ignore_index=True
)

assert len(expanded) == 80

# 정렬
columns = [
    "id",
    "text",
    "request_type",
    "intent_labels",
    "scenario_group",
    "review_status"
]

expanded = expanded[columns]

if OUTPUT.exists():
    raise SystemExit(
        "이미 파일이 존재해. 기존 데이터를 보호하기 위해 중단했어."
    )

expanded.to_excel(OUTPUT, index=False)

print("파일럿 데이터셋 생성 완료!")
print(f"전체 데이터: {len(expanded)}개")
print(f"저장 위치: {OUTPUT}")
print(expanded["request_type"].value_counts())
