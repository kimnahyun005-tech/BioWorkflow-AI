
from pathlib import Path
from collections import defaultdict, deque
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
SOURCE = BASE / "data" / "annotation_plan.xlsx"
OUTPUT = BASE / "data" / "annotation_drafts_450.xlsx"

# ----------------------------------------
# 1. 각 분석 목적별 연구 상황 5개
# ----------------------------------------

scenarios = {
    "DEG": [
        "암 조직과 정상 조직의 발현량 차이 비교",
        "항암제 처리 전후 차등발현 유전자 탐색",
        "실험군과 대조군의 RNA-seq 발현 비교",
        "시간에 따른 유전자 발현 변화 분석",
        "상향 및 하향 발현 유전자 검출"
    ],
    "COEXPRESSION": [
        "발현 패턴이 비슷한 유전자 군집 탐색",
        "유전자 공동발현 네트워크 구축",
        "발현 상관관계 기반 모듈 분석",
        "특정 표현형과 관련된 공동발현 모듈 탐색",
        "공동발현 모듈에서 핵심 유전자 조사"
    ],
    "DISEASE_GENE": [
        "TNBC 관련 유전자 조사",
        "폐암과 연관된 유전자 탐색",
        "당뇨병 관련 유전적 연관성 조사",
        "질병 관련 치료 표적 후보 조사",
        "특정 질환의 알려진 유전자 목록 수집"
    ],
    "COMPOUND_TARGET": [
        "천연 화합물의 표적 단백질 후보 탐색",
        "약물의 알려진 표적 정보 조사",
        "화합물의 표적 활성 실험 데이터 검색",
        "신규 후보 물질의 예상 표적 탐색",
        "특정 단백질에 대한 화합물 활성 기록 조사"
    ],
    "PPI": [
        "단백질 상호작용 네트워크 구축",
        "단백질 연결망의 허브 노드 탐색",
        "단백질 간 기능적 연관성 조사",
        "PPI 네트워크 중심성 분석",
        "후보 단백질들의 상호작용 관계 시각화"
    ],
    "ENRICHMENT": [
        "유전자 목록의 GO 풍부도 분석",
        "유전자 집합의 KEGG 경로 분석",
        "세포사멸 관련 경로의 풍부도 분석",
        "후보 유전자들의 생물학적 기능 분석",
        "신호전달 경로의 과대표현 분석"
    ],
    "DOCKING": [
        "화합물의 단백질 결합 자세 예측",
        "리간드의 결합 포켓 탐색",
        "후보 화합물들의 도킹 점수 비교",
        "특정 결합 부위에서 리간드 포즈 탐색",
        "단백질과 약물의 도킹 시뮬레이션"
    ],
    "MD": [
        "단백질 복합체의 분자 동역학 시뮬레이션",
        "시뮬레이션 궤적의 RMSD 분석",
        "아미노산 잔기별 RMSF 분석",
        "시간에 따른 단백질 구조 변화 분석",
        "리간드 결합 상태의 동역학적 변화 분석"
    ],
    "STRUCTURE_VIS": [
        "PDB 단백질 구조의 3차원 시각화",
        "단백질과 리간드의 결합 구조 표시",
        "단백질의 특정 아미노산 잔기 시각화",
        "분자 구조의 회전 및 확대 관찰",
        "단백질 복합체의 3D 구조 비교"
    ]
}

# 한국어 목적격 조사
def object_form(s):
    last = ord(s[-1])
    if 0xAC00 <= last <= 0xD7A3:
        has_final = (last - 0xAC00) % 28 != 0
        return s + ("을" if has_final else "를")
    raise ValueError(f"조사 처리 불가: {s}")

# 한 연구 상황을 다섯 가지 질문 형식으로 표현
def make_variants(task):
    return [
        f"{object_form(task)} 하고 싶어. 어떤 도구가 필요해?",
        f"{task} 방법을 알려줄 수 있어?",
        f"연구에서 {object_form(task)} 해야 하는데 뭘 쓰면 될까?",
        f"{task}에 적합한 분석 프로그램을 추천해줘.",
        f"{object_form(task)} 진행하려면 어떤 분석부터 시작해야 해?"
    ]

generated = defaultdict(deque)

def add(request_type, labels, text, group):
    generated[(request_type, labels)].append({
        "text": text,
        "scenario_group": group,
        "review_status": "draft",
        "notes": "자동 생성 초안 - 의미 및 라벨 검토 필요"
    })

# ----------------------------------------
# 2. 단일 분석 목적: 225개
# ----------------------------------------

for label, tasks in scenarios.items():
    for i, task in enumerate(tasks, 1):
        group = f"S_{label}_{i:02d}"

        for sentence in make_variants(task):
            add("SPECIFIC_TASK", label, sentence, group)

# ----------------------------------------
# 3. 복합 분석 목적: 75개
# ----------------------------------------

pairs = [
    ("DEG|COEXPRESSION",
     "차등발현 유전자 분석", "공동발현 모듈 탐색"),
    ("DEG|ENRICHMENT",
     "차등발현 유전자 검출", "관련 경로 풍부도 분석"),
    ("DEG|PPI",
     "차등발현 유전자 탐색", "관련 단백질 네트워크 분석"),
    ("COEXPRESSION|ENRICHMENT",
     "공동발현 모듈 분석", "모듈의 기능 풍부도 분석"),
    ("COEXPRESSION|PPI",
     "공동발현 유전자 탐색", "단백질 상호작용 네트워크 분석"),
    ("DISEASE_GENE|PPI",
     "질병 관련 유전자 탐색", "단백질 네트워크 분석"),
    ("DISEASE_GENE|ENRICHMENT",
     "질병 관련 유전자 수집", "유전자 기능 풍부도 분석"),
    ("DISEASE_GENE|COMPOUND_TARGET",
     "질병 관련 유전자 조사", "화합물 표적 후보 탐색"),
    ("COMPOUND_TARGET|PPI",
     "약물 표적 단백질 탐색", "표적 간 상호작용 분석"),
    ("COMPOUND_TARGET|DOCKING",
     "화합물 표적 후보 탐색", "표적과의 분자 도킹"),
    ("PPI|ENRICHMENT",
     "단백질 네트워크 분석", "관련 경로 풍부도 분석"),
    ("PPI|STRUCTURE_VIS",
     "단백질 네트워크 분석", "허브 단백질 구조 시각화"),
    ("DOCKING|MD",
     "화합물 결합 자세 예측", "분자 동역학 시뮬레이션"),
    ("DOCKING|STRUCTURE_VIS",
     "분자 도킹 분석", "결합 구조 시각화"),
    ("MD|STRUCTURE_VIS",
     "분자 동역학 분석", "시뮬레이션 구조 시각화")
]

def make_multi(a, b):
    return [
        f"{object_form(a)} 하고 이어서 {object_form(b)} 하고 싶어.",
        f"{a}하고 {b}까지 필요해. 도구 순서 알려줘.",
        f"{a}부터 {b}까지 연구 흐름을 만들어줘.",
        f"먼저 {object_form(a)} 한 다음 {object_form(b)} 하려고 해.",
        f"{a}도 해야 하고 {b}도 해야 하는데 어떤 프로그램이 좋아?"
    ]

for i, (labels, a, b) in enumerate(pairs, 1):
    for sentence in make_multi(a, b):
        add("SPECIFIC_TASK", labels, sentence, f"M_{i:02d}")

# ----------------------------------------
# 4. 전체 연구 목적: 20개
# ----------------------------------------

broad_goals = [
    "항암 후보 약물 발굴 연구",
    "질병 치료 표적 발굴 연구",
    "천연물의 작용 기전 연구",
    "네트워크 약리학 기반 연구",
    "신약 후보의 계산 분석 연구"
]

for i, goal in enumerate(broad_goals, 1):
    variants = [
        f"{object_form(goal)} 시작하려는데 전체 과정을 알려줘.",
        f"{goal}에 필요한 분석 순서를 설계하고 싶어.",
        f"{object_form(goal)} 처음부터 계획하려면 어떻게 해야 해?",
        f"{goal}용 분석 워크플로를 추천해줘."
    ]

    for sentence in variants:
        add("BROAD_GOAL", "", sentence, f"B_{i:02d}")

# ----------------------------------------
# 5. 모호한 요청: 25개
# ----------------------------------------

vague_topics = [
    "단백질 분석",
    "유전자 분석",
    "약물 분석",
    "실험 데이터 분석",
    "생물정보학 분석"
]

for i, topic in enumerate(vague_topics, 1):
    variants = [
        f"{topic} 좀 도와줘.",
        f"{object_form(topic)} 하고 싶은데 뭘 해야 해?",
        f"{topic} 관련 프로그램은 뭐가 좋아?",
        f"{topic} 어떻게 하는지 알려줘.",
        f"{topic}용 도구 추천해줘."
    ]

    for sentence in variants:
        add("NEEDS_CLARIFICATION", "", sentence, f"C_{i:02d}")

# ----------------------------------------
# 6. 지원 범위 외 요청: 25개
# ----------------------------------------

other_tasks = [
    "현미경 세포 영상 분할",
    "흉부 CT 영상 질병 분류",
    "아미노산 서열 기반 단백질 구조 예측",
    "단일세포 RNA-seq 세포 유형 군집화",
    "유전체 변이 호출"
]

for i, task in enumerate(other_tasks, 1):
    for sentence in make_variants(task):
        add("OUT_OF_SCOPE", "", sentence, f"O_{i:02d}")

# ----------------------------------------
# 7. 기존 계획표에 문장 채우기
# ----------------------------------------

existing = pd.read_excel(
    SOURCE, sheet_name="existing_80", dtype=str
).fillna("")

plan = pd.read_excel(
    SOURCE, sheet_name="new_370", dtype=str
).fillna("")

if len(existing) != 80 or len(plan) != 370:
    raise ValueError("기존 데이터 또는 계획표 행 수를 확인해줘.")

for idx, row in plan.iterrows():
    key = (row["request_type"], row["intent_labels"])

    if not generated[key]:
        raise ValueError(f"해당 라벨의 문장 부족: {key}")

    sample = generated[key].popleft()

    for col, value in sample.items():
        plan.at[idx, col] = value

# 남는 초안이 있으면 계획표와 불일치
remaining = sum(len(v) for v in generated.values())
assert remaining == 0, f"사용하지 않은 문장: {remaining}"

assert len(existing) + len(plan) == 450
assert plan["text"].str.strip().ne("").all()
assert plan["scenario_group"].str.strip().ne("").all()

# 기존 및 신규 문장 중복 검사
all_data = pd.concat([existing, plan], ignore_index=True)
normalized = all_data["text"].str.replace(
    r"\s+", "", regex=True
).str.lower()

duplicates = int(normalized.duplicated().sum())

if duplicates:
    print(f"주의: 중복 가능 문장 {duplicates}개 발견")

# 원본 보호
if OUTPUT.exists():
    raise FileExistsError(
        f"파일이 이미 존재해: {OUTPUT}"
    )

with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
    existing.to_excel(
        writer, sheet_name="existing_80", index=False
    )
    plan.to_excel(
        writer, sheet_name="new_370", index=False
    )
    all_data.to_excel(
        writer, sheet_name="all_450", index=False
    )

print("\n========== 데이터 초안 생성 ==========")
print(f"기존 데이터: {len(existing)}개")
print(f"추가 문장: {len(plan)}개")
print(f"전체 데이터: {len(all_data)}개")
print(f"중복 가능 문장: {duplicates}개")
print(f"저장 위치: {OUTPUT}")
print("\n※ 생성 문장은 모두 검토 전 초안이야.")
print("====================================")
