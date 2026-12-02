from pathlib import Path
import argparse
import json

import joblib
import numpy as np

from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents


# ========================================
# 1. 경로 및 설정
# ========================================
BASE = Path(__file__).resolve().parent.parent
CATALOG_FILE = BASE / "configs" / "tool_catalog.json"
MODEL_DIR = BASE / "models"
TYPE_MODEL_FILE = MODEL_DIR / "model_C_type.joblib"
INTENT_MODEL_FILE = MODEL_DIR / "model_C_intent.joblib"
LABELS_FILE = MODEL_DIR / "model_C_labels.joblib"
INTENT_THRESHOLD = 0.5


# ========================================
# 2. 모델 및 카탈로그 로드
# ========================================
def load_resources():
    required_files = [
        CATALOG_FILE,
        TYPE_MODEL_FILE,
        INTENT_MODEL_FILE,
        LABELS_FILE,
    ]
    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"필요한 파일이 없습니다: {path}")

    with CATALOG_FILE.open("r", encoding="utf-8") as f:
        catalog = json.load(f)

    type_model = joblib.load(TYPE_MODEL_FILE)
    intent_model = joblib.load(INTENT_MODEL_FILE)
    label_encoder = joblib.load(LABELS_FILE)

    # 파일을 로드할 때는 원본 카탈로그만 검증합니다.
    # 사용자의 예측 결과는 이 단계에 존재하지 않습니다.
    for intent_id, intent in catalog["intents"].items():
        for step in intent["workflow_steps"]:
            for tool_id in step["tool_ids"]:
                if tool_id not in catalog["tools"]:
                    raise ValueError(
                        f"{intent_id}에 등록되지 않은 도구가 있습니다: {tool_id}"
                    )

    for label in label_encoder.classes_:
        if str(label) not in catalog["intents"]:
            raise ValueError(f"카탈로그에 없는 분석 목적: {label}")

    return catalog, type_model, intent_model, label_encoder


# ========================================
# 3. NLP 모델 예측
# ========================================
def predict_request(text, type_model, intent_model, label_encoder):
    request_type = str(type_model.predict([text])[0])
    type_probs = type_model.predict_proba([text])[0]

    result = {
        "request_type": request_type,
        "type_confidence": float(np.max(type_probs)),
        "intent_labels": [],
        "intent_scores": {},
    }

    if request_type != "SPECIFIC_TASK":
        return result

    probabilities = intent_model.predict_proba([text])[0]
    for label, probability in zip(label_encoder.classes_, probabilities):
        label = str(label)
        score = float(probability)
        result["intent_scores"][label] = score
        if score >= INTENT_THRESHOLD:
            result["intent_labels"].append(label)

    return result


# ========================================
# 4. 분석 목적 순서 결정
# ========================================
def order_intents(labels, catalog):
    priority_map = {
        label: i
        for i, label in enumerate(catalog["intent_priority_order"])
    }
    remaining = set(labels)
    incoming = {label: set() for label in remaining}

    for rule in catalog["multi_intent_rules"]:
        before, after = rule["before"], rule["after"]
        if before in remaining and after in remaining:
            incoming[after].add(before)

    ordered = []
    while remaining:
        available = [
            label for label in remaining
            if not (incoming[label] & remaining)
        ]
        if not available:
            raise ValueError("분석 순서 규칙에 순환 관계가 있습니다.")

        next_label = min(
            available,
            key=lambda label: priority_map.get(label, 999),
        )
        ordered.append(next_label)
        remaining.remove(next_label)

    return ordered


# ========================================
# 5. 완료된 세부 작업 필터링
# ========================================

def select_workflow_steps(intent_label, steps, prediction=None):
    """Choose catalog steps using explicitly grounded context; do not mutate catalog."""
    prediction = prediction or {}
    completed = set(prediction.get("completed_subtasks", []))
    available = set(prediction.get("available_inputs", []))
    context = prediction.get("workflow_context", {})
    vis_preference = context.get("view_tool_preference")
    have_md_trajectory = (
        "MD_SIMULATION" in completed or "MD_TRAJECTORY" in available
    )

    for original_step in steps:
        step = dict(original_step)
        tool_ids = {
            str(tool_id).strip().lower()
            for tool_id in step.get("tool_ids", [])
        }

        # Do not reconstruct a completed STRING network. Cytoscape can load
        # the previously created network as an external file.
        if intent_label == "PPI" and "PPI_NETWORK" in completed:
            if "string" in tool_ids:
                continue
            if "cytoscape" in tool_ids:
                step["input_from"] = []
                step["condition"] = (
                    "이미 확보한 STRING 네트워크 파일을 Cytoscape에 불러와 "
                    "후속 시각화·분석을 진행하는 경우"
                )

        # An existing MD trajectory does not require a new OpenMM run.
        if intent_label == "MD" and have_md_trajectory:
            if "openmm" in tool_ids:
                continue
            if "mdanalysis" in tool_ids:
                step["input_from"] = []
                step["condition"] = (
                    "이미 확보한 MD 궤적과 호환되는 토폴로지를 이용해 "
                    "RMSD·RMSF 등의 지표를 계산하는 경우"
                )

        # Do not present a desktop viewer as an equivalent in-browser tool.
        # Honor an unambiguous named viewer; keep both as alternatives otherwise.
        if intent_label == "STRUCTURE_VIS" and vis_preference in tool_ids:
            step["tool_ids"] = [vis_preference]
            if vis_preference == "py3dmol":
                step["purpose"] = "브라우저/노트북에서 분자 구조를 대화형으로 시각화"
            elif vis_preference == "pymol":
                step["purpose"] = "PyMOL 데스크톱 환경에서 구조를 시각화하고 그림을 저장"

        yield step



def get_workflow_connections(ordered, catalog, prediction=None, answers=None):
    """Return catalog links plus strictly evidence-based context links.

    A conditional link indicates a possible upstream input dependency, NOT
    that the upstream analysis was successfully performed or validated.
    """
    prediction = prediction or {}
    answers = answers or {}
    ordered_set = set(ordered)
    rules = [dict(r) for r in catalog.get("multi_intent_rules", [])
             if r["before"] in ordered_set and r["after"] in ordered_set]

    # A saved MD trajectory is not automatically a continuation of a newly
    # requested docking job. This matches the Streamlit display.
    mode = answers.get("md_mode") or prediction.get("workflow_context", {}).get("md_mode_hint")
    if mode == "analyze":
        rules = [r for r in rules if (r["before"], r["after"]) != ("DOCKING", "MD")]

    ctx = prediction.get("workflow_context", {})
    if ("DISEASE_GENE" in ordered_set and "ENRICHMENT" in ordered_set
            and ctx.get("enrichment_input_source") == "DISEASE_GENE"):
        pair = ("DISEASE_GENE", "ENRICHMENT")
        if not any((r["before"], r["after"]) == pair for r in rules):
            rules.append({
                "before": pair[0], "after": pair[1],
                "when": ("질환 관련 분석에서 정리한 유전자 집합을 "
                         "후속 GO/경로 풍부도 분석의 입력으로 사용하는 경우"),
                "required": False,
                "source": "명시적 문장 문맥에서 파악한 조건부 연결",
            })
    return rules


# ========================================
# 6. 추천 결과 출력
# ========================================
def print_tool(tool_id, catalog):
    tool = catalog["tools"][tool_id]
    print(f"    도구: {tool['name']}")
    print(f"    역할: {tool['role']}")

    for title, key in [
        ("필요한 입력", "inputs"),
        ("예상 출력", "outputs"),
        ("선행 조건", "prerequisites"),
        ("주의사항", "limitations"),
    ]:
        print(f"    {title}:")
        for item in tool.get(key, []):
            print(f"      - {item}")

    print("    공식 사이트:", tool.get("official_url", "정보 없음"))


def show_workflow(labels, catalog, prediction=None):
    prediction = prediction or {}
    ordered = order_intents(labels, catalog)
    completed = set(prediction.get("completed_subtasks", []))
    available = set(prediction.get("available_inputs", []))
    context = prediction.get("workflow_context", {})

    print("\n========== 추천 워크플로 ==========")
    step_number = 1

    for intent_id in ordered:
        intent = catalog["intents"][intent_id]
        print(f"\n[{intent['name_ko']}]")

        steps = select_workflow_steps(
            intent_id, intent["workflow_steps"], prediction
        )
        for step in steps:
            status = (
                "기본 단계" if step["required"] else "조건부 선택 단계"
            )
            print(f"\n{step_number}. {step['title']} [{status}]")
            print(f"  목적: {step['purpose']}")
            print(f"  적용 조건: {step['condition']}")

            if step.get("input_from"):
                print(
                    "  앞 단계 입력 의존성:",
                    ", ".join(step["input_from"]),
                )

            tool_ids = step["tool_ids"]
            if len(tool_ids) > 1:
                print(
                    "  ※ 다음 도구는 목적과 실행 환경에 따라 "
                    "선택할 수 있는 대안입니다."
                )
            for tool_id in tool_ids:
                print_tool(tool_id, catalog)
                print()

            step_number += 1

    if len(ordered) > 1:
        matched_rules = get_workflow_connections(ordered, catalog, prediction)
        print("\n[분석 단계 간 조건부 연결]")
        if matched_rules:
            for rule in matched_rules:
                print(f"- {rule['before']} → {rule['after']}")
                print(f"  조건: {rule['when']}")
        else:
            print(
                "현재 등록된 직접 연결 규칙은 없습니다. "
                "각 분석의 실제 의존성을 별도로 확인하십시오."
            )

    # 이미 완료된 MD 시뮬레이션에 대해 수행 방식을 다시 묻지 않습니다.
    questions = []
    for intent_id in ordered:
        if intent_id == "MD":
            mode = context.get("md_mode_hint")
            metric = context.get("md_metric_hint")
            if "MD_SIMULATION" in completed or "MD_TRAJECTORY" in available:
                mode = "analyze"
            if mode == "simulate":
                questions.append("새 시뮬레이션에 사용할 시스템, 힘장 및 실행 조건은 준비되었습니까?")
                continue
            if mode in {"analyze", "both"}:
                if metric in {"rmsd", "both"}:
                    questions.append("RMSD 계산에 사용할 참조 구조와 원자 선택 기준은 정하셨습니까?")
                elif metric == "rmsf":
                    questions.append("RMSF 분석에 사용할 원자·잔기 선택과 정렬 기준은 정하셨습니까?")
                else:
                    questions.append("궤적에서 어떤 분석 지표를 계산하고자 하십니까?")
                continue

        if intent_id == "PPI" and context.get("ppi_scope_hint") == "hub":
            questions.append(
                "보유한 STRING 네트워크 파일 형식과 허브 선정 기준을 확인하셨습니까?"
            )
            continue
        questions.extend(
            catalog["intents"][intent_id].get("clarification_questions", [])[:1]
        )

    if questions:
        print("\n[추가로 확인하면 좋은 정보]")
        for question in dict.fromkeys(questions):
            print(f"- {question}")

    print("\n※ 본 결과는 분석 도구 추천안입니다.")
    print("※ 실제 입력 파일의 적합성은 자동 검증하지 않았습니다.")
    print("※ 조건부 선택 단계가 모두 필수인 것은 아닙니다.")


# ========================================
# 7. 사용자 요청 처리
# ========================================
def recommend(text, catalog, type_model, intent_model, label_encoder):
    raw = predict_request(
        text, type_model, intent_model, label_encoder
    )
    prediction = refine_intents(text, raw)
    prediction = apply_scope_guard(text, prediction)
    prediction = refine_workflow_intents(text, prediction)

    if prediction.get("unsupported_tasks"):
        print("\n[현재 지원하지 않는 작업]", ", ".join(prediction["unsupported_tasks"]))
    if prediction.get("rule_removed"):
        print("\n[문맥에 따라 제외된 분석 목적]", ", ".join(prediction["rule_removed"]))
    if prediction.get("available_inputs"):
        print("\n[사용자가 보유했다고 언급한 자료]", ", ".join(prediction["available_inputs"]))

    if prediction.get("completed_subtasks"):
        print(
            "\n[완료된 세부 작업]",
            ", ".join(prediction["completed_subtasks"]),
        )
    if prediction.get("completed_intents"):
        print(
            "\n[이미 완료한 분석 - 추천에서 제외]",
            ", ".join(prediction["completed_intents"]),
        )
    if prediction.get("excluded_intents"):
        print(
            "\n[사용자가 제외한 분석]",
            ", ".join(prediction["excluded_intents"]),
        )
    if prediction.get("rule_added"):
        print(
            "\n[규칙으로 보완한 분석 목적]",
            ", ".join(prediction["rule_added"]),
        )
    if prediction.get("review_candidates"):
        print(
            "\n[추가 확인이 필요한 분석 목적]",
            ", ".join(prediction["review_candidates"]),
        )

    print("\n===================================")
    print("BioWorkflow AI")
    print("===================================")
    print("\n입력 문장:")
    print(text)

    request_type = prediction["request_type"]
    print("\n[요청 유형]")
    print(request_type)
    print(f"원래 요청 유형 모델 점수: {prediction['type_confidence']:.3f}")
    raw_type = prediction.get("model_request_type", raw.get("request_type"))
    if request_type != raw_type:
        print(f"※ 규칙 적용 전 모델 요청 유형: {raw_type}")
        print("※ 표시된 점수는 보정 후 요청 유형의 확률이 아닙니다.")

    if request_type == "BROAD_GOAL":
        print(
            "\n전체 연구 목표로 분류했습니다. "
            "보유한 데이터와 기대하는 결과를 구체적으로 알려 주십시오."
        )
        return
    if request_type == "NEEDS_CLARIFICATION":
        print(
            "\n분석 목적이 모호합니다. "
            "입력 데이터와 수행할 작업을 구체적으로 알려 주십시오."
        )
        return
    if request_type == "OUT_OF_SCOPE":
        print("\n현재 지원하는 분석 목적의 범위 밖으로 분류했습니다.")
        print("지원 범위:", ", ".join(catalog["intents"]))
        return
    if prediction.get("needs_clarification"):
        print(
            "\n새로 수행할 분석 목적을 명확하게 확인하지 못했습니다. "
            "수행할 작업을 조금 더 자세히 알려 주십시오."
        )
        return

    labels = prediction["intent_labels"]
    print("\n[진단: 전체 분석 목적 예측 점수]")
    for label, score in sorted(
        prediction["intent_scores"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        selected = "선택" if score >= INTENT_THRESHOLD else "미선택"
        print(f"{label:<18} {score:.4f}  [{selected}]")

    if not labels:
        print(
            "\n최종 선택된 분석 목적이 없습니다. "
            "입력 데이터와 수행할 작업을 구체적으로 알려 주십시오."
        )
        return

    print("\n[최종 분석 목적]")
    for label in labels:
        score = prediction["intent_scores"].get(label, 0.0)
        name = catalog["intents"][label]["name_ko"]
        print(f"- {label} ({name}): {score:.3f}")

    print(
        "\n※ 점수는 분류 모델의 예측값이며, "
        "실제 정답 확률로 보정된 값은 아닙니다."
    )
    show_workflow(labels, catalog, prediction)


# ========================================
# 8. CLI 실행
# ========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--text", type=str, default=None,
        help="분석하고자 하는 자연어 요청",
    )
    args = parser.parse_args()

    resources = load_resources()
    print("모델 C와 도구 카탈로그를 불러왔습니다.")

    if args.text is not None:
        recommend(args.text, *resources)
        return

    while True:
        print("\n분석하고자 하는 내용을 입력해 주십시오.")
        print("종료하려면 exit를 입력해 주십시오.")
        try:
            text = input("입력 > ").strip()
        except EOFError:
            break

        if text.lower() in {"exit", "quit"}:
            print("프로그램을 종료합니다.")
            break
        if not text:
            print("분석 요청 문장을 입력해 주십시오.")
            continue
        recommend(text, *resources)


if __name__ == "__main__":
    main()
