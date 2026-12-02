"""Regression checks for STEP30 intent rules (NOT an independent evaluation)."""
from intent_rules import refine_intents

LABELS = [
    "DEG", "COEXPRESSION", "DISEASE_GENE", "COMPOUND_TARGET", "PPI",
    "ENRICHMENT", "DOCKING", "MD", "STRUCTURE_VIS",
]


def fake_prediction(labels=(), request_type="SPECIFIC_TASK"):
    return {
        "request_type": request_type,
        "intent_labels": list(labels),
        "intent_scores": {label: 0.55 if label in labels else 0.1 for label in LABELS},
    }


CASES = [
    (
        "완료된 도킹과 MD 시뮬레이션, 기존 궤적 분석",
        "도킹이랑 MD 시뮬레이션은 이미 끝났어. 저장된 trajectory와 topology 파일로 RMSD만 계산하고 싶은데 어떤 툴이 필요해?",
        ["MD"], {"MD"}, {"DOCKING"}, {"MD_SIMULATION"}
    ),
    (
        "도킹을 명시적으로 제외하고 PyMOL 사용",
        "도킹은 수행하지 않고 PyMOL에서 단백질 입체구조 그림만 저장하겠습니다.",
        ["STRUCTURE_VIS"], {"STRUCTURE_VIS"}, {"DOCKING"}, set()
    ),
    (
        "도킹은 이미 완료, MD 새로 시작",
        "분자 도킹은 이미 끝냈고 분자동역학만 새로 진행하고 싶어",
        ["MD"], {"MD"}, {"DOCKING"}, set()
    ),
    (
        "도킹 제외, 화합물 표적 탐색",
        "분자 도킹은 하지 말고 화합물 표적 후보만 찾아줘",
        ["DOCKING"], {"COMPOUND_TARGET"}, {"DOCKING"}, set()
    ),
    (
        "명시적 도킹 요청",
        "동역학은 하지 않겠습니다. 먼저 수용체에 화합물이 어떻게 배치되는지 도킹만 수행해 주십시오.",
        [], {"DOCKING"}, {"MD"}, set()
    ),
    (
        "다중 목적",
        "천연물의 표적 후보를 알아낸 뒤 해당 단백질에 도킹하고, 선정한 포즈로 MD 시뮬레이션을 진행하겠습니다.",
        ["COMPOUND_TARGET", "DOCKING"], {"COMPOUND_TARGET", "DOCKING", "MD"}, set(), set()
    ),
    (
        "허브와 구조 확인",
        "암 조직과 정상 조직에서 발현이 달라지는 유전자를 찾고, 이 유전자들의 PPI 네트워크에서 핵심 단백질을 고른 다음 3D 구조도 확인하고 싶어.",
        ["DEG"], {"DEG", "PPI", "STRUCTURE_VIS"}, set(), set()
    ),
    (
        "공동발현과 PPI 동시 요청",
        "유전자 공동발현 모듈을 찾고 단백질 상호작용 네트워크도 분석하고 싶어",
        ["COEXPRESSION", "PPI"], {"COEXPRESSION", "PPI"}, set(), set()
    ),
    (
        "완료 후 명시적 재수행",
        "도킹은 이미 끝났지만 다른 화합물로 도킹을 다시 해 보고 싶어",
        ["DOCKING"], {"DOCKING"}, set(), set()
    ),
]


def main():
    for title, text, raw, expected, blocked, subtask in CASES:
        result = refine_intents(text, fake_prediction(raw))
        actual = set(result["intent_labels"])
        blocked_actual = set(result["excluded_intents"] + result["completed_intents"])
        subtask_actual = set(result.get("completed_subtasks", []))
        assert actual == expected, (title, "intents", actual, expected)
        assert blocked.issubset(blocked_actual), (title, "blocked", blocked_actual, blocked)
        assert subtask.issubset(subtask_actual), (title, "subtasks", subtask_actual, subtask)
        print(f"PASS: {title}")
    print("PASS: 9 regression checks (mocked classifier outputs)")


if __name__ == "__main__":
    main()
