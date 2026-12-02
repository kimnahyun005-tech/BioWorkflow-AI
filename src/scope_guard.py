import re
import unicodedata

from intent_rules import EXPLICIT_PATTERNS


UNSUPPORTED_TASKS = {
    "16S rRNA 및 미생물 군집 분석": [
        r"16\s*S(?:\s*rRNA)?.{0,60}(?:군집|다양성|미생물|분류|분석)",
        r"(?:미생물|마이크로바이옴).{0,25}(?:군집|다양성|조성)",
    ],
    "ATAC-seq 및 염색질 접근성 분석": [
        r"ATAC[\s-]*seq.{0,70}(?:염색질|크로마틴|접근성|피크|peak|모티프|motif)",
        r"(?:염색질|크로마틴).{0,20}(?:접근성|피크|peak)",
    ],
    "단일세포 유형 분류 및 주석": [
        r"(?:단일\s*세포|single[\s-]*cell|scRNA[\s-]*seq).{0,70}(?:세포\s*(?:유형|타입)|주석|annotation|군집화|클러스터링)",
    ],
    "유전체 변이 호출 및 조립": [
        r"variant\s*calling",
        r"변이\s*(?:호출|검출)",
        r"genome\s*assembly",
        r"유전체\s*조립",
    ],
    "일반 생활 및 비연구 요청": [
        r"(?:저녁|점심|아침).{0,15}(?:메뉴|추천)",
        r"(?:음식|요리).{0,15}(?:추천|레시피)",
    ],
}


def detect_unsupported_tasks(text):
    text = unicodedata.normalize("NFKC", text)
    found = []

    for name, patterns in UNSUPPORTED_TASKS.items():
        if any(
            re.search(pattern, text, re.IGNORECASE)
            for pattern in patterns
        ):
            found.append(name)

    return found


def detect_supported_intents(text, prediction):
    text = unicodedata.normalize("NFKC", text)

    blocked = set(
        prediction.get("excluded_intents", [])
    ) | set(
        prediction.get("completed_intents", [])
    )

    found = set()

    for label, patterns in EXPLICIT_PATTERNS.items():
        if label in blocked:
            continue

        if any(
            re.search(pattern, text, re.IGNORECASE)
            for pattern in patterns
        ):
            found.add(label)

    return found


def apply_scope_guard(text, prediction):
    result = dict(prediction)

    unsupported = detect_unsupported_tasks(text)
    supported = detect_supported_intents(text, prediction)

    result["unsupported_tasks"] = unsupported
    result["scope_status"] = "SUPPORTED"
    result["model_request_type"] = prediction.get(
        "request_type"
    )

    if not unsupported:
        return result

    if supported:
        result["scope_status"] = "PARTIAL_SUPPORT"
        result["supported_mentions"] = sorted(supported)
        return result

    result["scope_status"] = "OUT_OF_SCOPE"
    result["request_type"] = "OUT_OF_SCOPE"
    result["intent_labels"] = []
    result["rule_added"] = []
    result["needs_clarification"] = False

    return result


def main():
    cases = [
        (
            "16S rRNA 데이터로 미생물 군집을 분석하고 싶습니다.",
            "OUT_OF_SCOPE",
        ),
        (
            "ATAC-seq 데이터에서 염색질 접근성 피크를 찾고 싶습니다.",
            "OUT_OF_SCOPE",
        ),
        (
            "단일세포 RNA-seq의 세포 유형을 분류하고 주석을 달고 싶습니다.",
            "OUT_OF_SCOPE",
        ),
        (
            "RNA-seq 데이터의 차등발현 유전자를 찾고 싶습니다.",
            "SUPPORTED",
        ),
        (
            "ATAC-seq 염색질 접근성을 분석하고 RNA-seq 차등발현도 분석하고 싶습니다.",
            "PARTIAL_SUPPORT",
        ),
    ]

    for text, expected in cases:
        fake = {
            "request_type": "SPECIFIC_TASK",
            "type_confidence": 0.6,
            "intent_labels": [],
            "intent_scores": {},
            "excluded_intents": [],
            "completed_intents": [],
        }

        result = apply_scope_guard(text, fake)
        actual = result["scope_status"]

        assert actual == expected, (
            f"기대: {expected}, 실제: {actual}, 문장: {text}"
        )

        print(f"PASS: {actual}")

    print("\nPASS: 5 scope-guard checks")


if __name__ == "__main__":
    main()
