#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BioWorkflow AI STEP 33 - initial-web-state workflow evaluation.

NO training happens here. Existing 50 cases have already been inspected during
system development; this is regression/development diagnostics, not a fresh
independent held-out benchmark.

Reads the ACTUAL pure decision functions from the installed src/app.py and
src/workflow_engine.py with Python AST, without running Streamlit UI. Therefore
this is a projection of the initial rendered web state, not browser automation,
not a completed follow-up conversation, and not execution of bioinformatics tools.

Usage (from project root):
 python src/evaluate_workflow_step33.py --self-test
 python src/evaluate_workflow_step33.py --predictions results/independent_eval/independent_predictions_50.csv --gold data/workflow_gold_step33.csv
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unicodedata


REQUIRED_APP_FUNCS = (
    "seed_answers_from_query", "should_show_step", "next_question",
    "step_status", "preparation_tasks", "filtered_connections",
)
REQUIRED_ENGINE_FUNCS = ("order_intents", "select_workflow_steps")


def load_csv(path: Path):
    if not path.is_file():
        raise SystemExit(f"CSV 파일이 없습니다: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def save_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_project_functions(source: Path, names: tuple[str, ...], environment: dict):
    """Compile only whitelisted function DEFINITIONS from local project source.

    This avoids Streamlit session/runtime requirements while using the exact
    live conditional-selection code. Does not invoke arbitrary module top-level.
    """
    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    found = {
        node.name: node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in names
    }
    missing = sorted(set(names) - set(found))
    if missing:
        raise RuntimeError(f"{source.name}에 필요한 함수가 없습니다: {missing}. STEP 32 app.py를 확인하십시오.")
    if any(found[x].decorator_list for x in found):
        raise RuntimeError("평가 대상 함수에 데코레이터가 있습니다. 직접 검토해야 합니다.")
    selected = [found[x] for x in names]
    namespace = dict(environment)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return {name: namespace[name] for name in names}


def load_ui_projector(root: Path, app_path=None, engine_path=None):
    app_path = Path(app_path) if app_path else root / "src" / "app.py"
    engine_path = Path(engine_path) if engine_path else root / "src" / "workflow_engine.py"
    if not app_path.is_file() or not engine_path.is_file():
        raise RuntimeError("src/app.py 또는 src/workflow_engine.py 파일을 찾지 못했습니다.")

    session = SimpleNamespace(bio_answers={}, bio_inferred_answers={})
    st_stub = SimpleNamespace(session_state=session)
    app = extract_project_functions(app_path, REQUIRED_APP_FUNCS, {
        "st": st_stub, "re": re, "unicodedata": unicodedata,
    })
    engine = extract_project_functions(engine_path, REQUIRED_ENGINE_FUNCS, {})
    return SimpleNamespace(app=app, engine=engine, state=session, app_path=app_path, engine_path=engine_path)


def project_initial_web(text: str, prediction: dict, catalog: dict, projector):
    """Mirror first-render, with only explicit auto-seeded answers.

    No hypothetical follow-up answers are fabricated; conditional steps remain
    visible but NOT automatically counted as committed recommendations.
    """
    result = {
        "request_type": prediction.get("request_type", ""),
        "intent_labels": list(prediction.get("intent_labels", [])),
        "ordered_intents": [],
        "inferred_answers": {},
        "next_question_key": "",
        "displayed_step_ids": [],
        "displayed_tool_ids": [],
        "committed_tool_ids": [],
        "conditional_tool_ids": [],
        "prepared_tasks": [],
        "displayed_edges": [],
        "notes": "",
    }
    if prediction.get("request_type") != "SPECIFIC_TASK" or prediction.get("needs_clarification"):
        result["notes"] = "웹에서 분석 워크플로 생성을 중단하는 요청 유형/상태"
        return result
    labels = [x for x in prediction.get("intent_labels", []) if x in catalog["intents"]]
    if not labels:
        result["notes"] = "워크플로를 생성할 선택 분석 목적 없음"
        return result

    state = projector.state
    state.bio_answers = {}
    state.bio_inferred_answers = {}
    projector.app["seed_answers_from_query"](text, prediction)
    answers = dict(state.bio_answers)
    ordered = projector.engine["order_intents"](labels, catalog)
    result["inferred_answers"] = answers
    result["ordered_intents"] = ordered
    result["next_question_key"] = projector.app["next_question"](ordered, answers) or ""

    displayed_tools = []
    committed_tools = []
    conditional_tools = []
    step_ids = []
    preps = []
    for label in ordered:
        steps = projector.engine["select_workflow_steps"](
            label, catalog["intents"][label]["workflow_steps"], prediction
        )
        preps.extend(f"{label}:{title}" for title, detail in projector.app["preparation_tasks"](label, answers))
        for step in steps:
            if not projector.app["should_show_step"](label, step, answers):
                continue
            step_ids.append(step["id"])
            # Matches app.py's '사용자 선택 단계/요청된 기본 단계' distinction.
            status = projector.app["step_status"](label, step, answers)
            selected = status.startswith("사용자 선택 단계") or status.startswith("요청된 기본 단계")
            for tool in step["tool_ids"]:
                displayed_tools.append(tool)
                if selected:
                    committed_tools.append(tool)
                else:
                    conditional_tools.append(tool)

    result["displayed_step_ids"] = step_ids
    result["displayed_tool_ids"] = list(dict.fromkeys(displayed_tools))
    result["committed_tool_ids"] = list(dict.fromkeys(committed_tools))
    result["conditional_tool_ids"] = list(dict.fromkeys(conditional_tools))
    result["prepared_tasks"] = preps
    result["displayed_edges"] = [
        [rule["before"], rule["after"]]
        for rule in projector.app["filtered_connections"](ordered, answers, catalog)
    ]
    return result


def parse_json_field(row, key, entry_id):
    raw = (row.get(key) or "[]").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{entry_id} {key} JSON 문법 오류: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValueError(f"{entry_id} {key}: JSON 배열이어야 합니다.")
    return parsed


def score_case(p, gold):
    """Diagnostics of *group coverage* and explicit restriction violations.

    OR alternatives inside each required group, AND between groups. This is
    NOT tool execution quality, end-to-end conditional tool precision, nor
    correctness of hypothetical unanswered follow-ups.
    """
    rid = gold["id"]
    groups = parse_json_field(gold, "required_tool_groups_json", rid)
    optional = parse_json_field(gold, "optional_tool_groups_json", rid)
    req_edges = parse_json_field(gold, "required_edges_json", rid)
    parallels = parse_json_field(gold, "parallel_group_json", rid)
    forbidden_ids = parse_json_field(gold, "forbidden_tool_ids_json", rid)
    forbidden_edges = parse_json_field(gold, "forbidden_edges_json", rid)
    if any(not isinstance(g, list) or not g or not all(isinstance(x, str) for x in g)
           for g in groups + optional):
        raise ValueError(f"{rid}: required/optional 그룹은 비어 있지 않은 문자열 배열이어야 합니다.")
    if any(not isinstance(edge, list) or len(edge) != 2 for edge in req_edges + parallels + forbidden_edges):
        raise ValueError(f"{rid}: 순서 및 병렬 제약은 두 항목으로 이루어진 배열이어야 합니다.")

    displayed = set(p["displayed_tool_ids"])
    committed = set(p["committed_tool_ids"])
    allowed = {tool for group in groups + optional for tool in group}
    required_disp = sum(bool(displayed.intersection(g)) for g in groups)
    required_commit = sum(bool(committed.intersection(g)) for g in groups)
    extraneous_commit = sorted(committed - allowed)
    forbidden_displayed = sorted(displayed.intersection(forbidden_ids))
    forbidden_committed = sorted(committed.intersection(forbidden_ids))
    # Group-aware *proxy*: OR-acceptable tools count as one matched group;
    # unneeded committed tools count as proxy false positives. Conditional
    # alternatives visible on screen do NOT count as committed.
    proxy_false_positives = sorted(set(extraneous_commit) | set(forbidden_committed))
    proxy_tp = required_commit
    proxy_fp = len(proxy_false_positives)
    proxy_fn = len(groups) - required_commit
    edges = {tuple(e) for e in p["displayed_edges"]}
    ordered = p["ordered_intents"]
    edge_hits = sum(tuple(e) in edges and all(x in ordered for x in e)
                    and ordered.index(e[0]) < ordered.index(e[1]) for e in req_edges)
    parallel_ok = all(tuple(e) not in edges and tuple(reversed(e)) not in edges for e in parallels)
    forbidden_edges_present = [e for e in forbidden_edges if tuple(e) in edges]

    return {
        "gold_required_group_count": len(groups),
        "required_groups_displayed_hits": required_disp,
        "required_groups_committed_hits": required_commit,
        "extraneous_committed_tools": extraneous_commit,
        "committed_tool_group_proxy_tp": proxy_tp,
        "committed_tool_group_proxy_fp": proxy_fp,
        "committed_tool_group_proxy_fn": proxy_fn,
        "forbidden_displayed_tools": forbidden_displayed,
        "forbidden_committed_tools": forbidden_committed,
        "gold_required_edge_count": len(req_edges),
        "required_edges_present_and_ordered": edge_hits,
        "parallel_constraints_pass": parallel_ok,
        "forbidden_edges_present": forbidden_edges_present,
    }


def validate_gold(gold_rows, predictions_rows, catalog):
    if len(gold_rows) != 50 or len(predictions_rows) != 50:
        raise SystemExit("이 평가 구성은 50개 문장용입니다. 행 개수를 확인하십시오.")
    ids = [f"T{i:03d}" for i in range(1, 51)]
    if [x.get("id") for x in gold_rows] != ids or [x.get("id") for x in predictions_rows] != ids:
        raise SystemExit("예측/정답 CSV의 ID는 T001~T050 순서로 일치해야 합니다.")
    valid_tool_ids = set(catalog["tools"])
    valid_intents = set(catalog["intents"])
    for row in gold_rows:
        rid = row["id"]
        for key in ("required_tool_groups_json", "optional_tool_groups_json", "forbidden_tool_ids_json"):
            value = parse_json_field(row, key, rid)
            tools = [x for group in value for x in group] if key.endswith("groups_json") else value
            invalid = set(tools) - valid_tool_ids
            if invalid:
                raise SystemExit(f"{rid}: 카탈로그에 없는 도구 ID {invalid}")
        for key in ("required_edges_json", "parallel_group_json", "forbidden_edges_json"):
            pairs = parse_json_field(row, key, rid)
            invalid = {x for pair in pairs for x in pair} - valid_intents
            if invalid:
                raise SystemExit(f"{rid}: 카탈로그에 없는 목적 ID {invalid}")


def self_test(root: Path, app=None, engine=None, catalog=None):
    projector = load_ui_projector(root, app, engine)
    catalog_file = Path(catalog) if catalog else root / "configs" / "tool_catalog.json"
    c = json.loads(catalog_file.read_text(encoding="utf-8"))

    t024 = {
        "request_type": "SPECIFIC_TASK", "intent_labels": ["MD"],
        "completed_subtasks": ["MD_SIMULATION"],
    }
    txt024 = "도킹이랑 MD 시뮬레이션은 이미 끝났어. 저장된 trajectory와 topology 파일로 RMSD만 계산하고 싶은데 어떤 툴이 필요해?"
    p = project_initial_web(txt024, t024, c, projector)
    assert p["inferred_answers"] == {"md_mode": "analyze", "md_files": "both"}, p
    assert "openmm" not in p["displayed_tool_ids"], p
    assert "mdanalysis" in p["committed_tool_ids"], p
    assert p["next_question_key"] == "md_reference", p
    print("PASS: 완료된 MD - OpenMM 제외, MDAnalysis 선택, RMSD 질문")

    t027 = {"request_type":"SPECIFIC_TASK", "intent_labels":["STRUCTURE_VIS"], "completed_subtasks": []}
    p = project_initial_web("도킹은 수행하지 않고 PyMOL에서 단백질 입체구조 그림만 저장하겠습니다.",t027,c,projector)
    assert "autodock_vina" not in p["displayed_tool_ids"], p
    assert "pymol" in p["committed_tool_ids"], p
    print("PASS: 도킹 제외 및 구조 시각화 화면")

    t049 = {"request_type":"OUT_OF_SCOPE", "intent_labels":[]}
    p = project_initial_web("ATAC-seq 데이터에서 염색질 접근성 피크를 찾고 싶습니다.", t049,c,projector)
    assert not p["displayed_tool_ids"] and not p["ordered_intents"], p
    print("PASS: 미지원 요청에 도구를 표시하지 않음")

    gold = {"id":"TEST","required_tool_groups_json":"[[\"pymol\",\"py3dmol\"]]",
            "optional_tool_groups_json":"[]","required_edges_json":"[]",
            "parallel_group_json":"[]", "forbidden_tool_ids_json":"[]", "forbidden_edges_json":"[]"}
    score = score_case({**p,"displayed_tool_ids":["pymol","py3dmol"],"committed_tool_ids":["pymol","py3dmol"]}, gold)
    assert score["required_groups_committed_hits"] == 1, score
    assert score["extraneous_committed_tools"] == [], score
    print("PASS: 두 대안 도구를 필수 그룹 하나로 취급")
    print("PASS: 4 STEP33 projector/rubric checks (no model files required)")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--self-test", action="store_true", help="모델 파일 없이 코드 연결 자체 점검")
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    cli.add_argument("--app", type=Path, default=None)
    cli.add_argument("--engine", type=Path, default=None)
    cli.add_argument("--catalog", type=Path, default=None)
    cli.add_argument("--predictions", type=Path, default=Path("results/independent_eval/independent_predictions_50.csv"))
    cli.add_argument("--gold", type=Path, default=Path("data/workflow_gold_step33.csv"))
    cli.add_argument("--outdir", type=Path, default=Path("results/workflow_step33"))
    cli.add_argument("--require-approved", action="store_true", help="워크플로 정답 기준 50개 승인 확인 강제")
    args = cli.parse_args()
    root = args.root.resolve()
    if args.self_test:
        self_test(root, args.app, args.engine, args.catalog)
        return

    sys.path.insert(0, str(root / "src"))
    try:
        from workflow_engine import load_resources, predict_request
        from intent_rules import refine_intents
        from scope_guard import apply_scope_guard
    except Exception as exc:
        raise SystemExit("최신 STEP30/31/32 모듈을 가져오지 못했습니다: " + str(exc)) from exc
    projector = load_ui_projector(root, args.app, args.engine)
    catalog, type_model, intent_model, label_encoder = load_resources()
    gold_rows = load_csv(args.gold)
    pred_rows = load_csv(args.predictions)
    validate_gold(gold_rows, pred_rows, catalog)

    approved = [r["id"] for r in gold_rows if r.get("rubric_approval", "").strip().lower() == "approved"]
    if args.require_approved and len(approved) != 50:
        raise SystemExit(f"워크플로 정답 기준 승인되지 않은 문항: {50-len(approved)}개. CSV rubric_approval을 검토하십시오.")
    outputs = []
    aggregates = {
        "required_groups": 0, "required_groups_displayed": 0, "required_groups_committed": 0,
        "required_edges": 0, "required_edges_present_and_ordered": 0,
        "forbidden_displayed_cases": 0, "forbidden_committed_cases": 0,
        "parallel_violations": 0, "forbidden_edge_cases": 0,
        "cases_without_workflow": 0,
        "committed_group_proxy_tp": 0, "committed_group_proxy_fp": 0,
        "committed_group_proxy_fn": 0,
    }
    for i, (row, gold) in enumerate(zip(pred_rows, gold_rows), start=1):
        text = row["text"].strip()
        raw = predict_request(text, type_model, intent_model, label_encoder)
        prediction = apply_scope_guard(text, refine_intents(text, raw))
        projected = project_initial_web(text, prediction, catalog, projector)
        evaluation = score_case(projected, gold)
        aggregates["required_groups"] += evaluation["gold_required_group_count"]
        aggregates["required_groups_displayed"] += evaluation["required_groups_displayed_hits"]
        aggregates["required_groups_committed"] += evaluation["required_groups_committed_hits"]
        aggregates["committed_group_proxy_tp"] += evaluation["committed_tool_group_proxy_tp"]
        aggregates["committed_group_proxy_fp"] += evaluation["committed_tool_group_proxy_fp"]
        aggregates["committed_group_proxy_fn"] += evaluation["committed_tool_group_proxy_fn"]
        aggregates["required_edges"] += evaluation["gold_required_edge_count"]
        aggregates["required_edges_present_and_ordered"] += evaluation["required_edges_present_and_ordered"]
        aggregates["forbidden_displayed_cases"] += bool(evaluation["forbidden_displayed_tools"])
        aggregates["forbidden_committed_cases"] += bool(evaluation["forbidden_committed_tools"])
        aggregates["parallel_violations"] += not evaluation["parallel_constraints_pass"]
        aggregates["forbidden_edge_cases"] += bool(evaluation["forbidden_edges_present"])
        aggregates["cases_without_workflow"] += not bool(projected["displayed_tool_ids"])
        def pack(value):
            return json.dumps(value, ensure_ascii=False)
        outputs.append({
            "id": row["id"], "text": text, "gold_request_type": row["gold_request_type"],
            "actual_request_type": prediction["request_type"],
            "gold_intents": row["gold_intents"],
            "actual_intents": "|".join(projected["ordered_intents"]),
            "rubric_approval": gold.get("rubric_approval", "pending"),
            "initial_inferred_answers_json": pack(projected["inferred_answers"]),
            "next_question_key": projected["next_question_key"],
            "actual_displayed_steps_json": pack(projected["displayed_step_ids"]),
            "actual_displayed_tools_json": pack(projected["displayed_tool_ids"]),
            "actual_committed_tools_json": pack(projected["committed_tool_ids"]),
            "actual_conditional_tools_json": pack(projected["conditional_tool_ids"]),
            "gold_required_groups_json": gold["required_tool_groups_json"],
            "required_groups_displayed_hits": evaluation["required_groups_displayed_hits"],
            "required_groups_committed_hits": evaluation["required_groups_committed_hits"],
            "required_group_count": evaluation["gold_required_group_count"],
            "committed_group_proxy_tp": evaluation["committed_tool_group_proxy_tp"],
            "committed_group_proxy_fp": evaluation["committed_tool_group_proxy_fp"],
            "committed_group_proxy_fn": evaluation["committed_tool_group_proxy_fn"],
            "extraneous_committed_tools_json": pack(evaluation["extraneous_committed_tools"]),
            "forbidden_displayed_tools_json": pack(evaluation["forbidden_displayed_tools"]),
            "forbidden_committed_tools_json": pack(evaluation["forbidden_committed_tools"]),
            "gold_edges_json": gold["required_edges_json"],
            "actual_edges_json": pack(projected["displayed_edges"]),
            "required_edges_present_and_ordered": evaluation["required_edges_present_and_ordered"],
            "required_edge_count": evaluation["gold_required_edge_count"],
            "parallel_constraints_pass": evaluation["parallel_constraints_pass"],
            "forbidden_edges_present_json": pack(evaluation["forbidden_edges_present"]),
            "preparation_tasks_json": pack(projected["prepared_tasks"]),
            "manual_input_condition_check": "",
            "manual_question_appropriateness_check": "",
            "manual_tool_selection_check": "",
            "manual_order_check": "",
            "manual_comments": "",
        })
        print(f"[{i:02d}/50] {row['id']}", end="\r" if i < 50 else "\n", flush=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    save_csv(args.outdir / "workflow_step33_initial_projection_50.csv", outputs)
    if aggregates["required_groups"]:
        aggregates["displayed_group_coverage"] = aggregates["required_groups_displayed"]/aggregates["required_groups"]
        aggregates["committed_group_coverage"] = aggregates["required_groups_committed"]/aggregates["required_groups"]
    pr = aggregates["committed_group_proxy_tp"]
    pp = aggregates["committed_group_proxy_fp"]
    pn = aggregates["committed_group_proxy_fn"]
    precision = pr/(pr+pp) if pr+pp else 0.0
    recall = pr/(pr+pn) if pr+pn else 0.0
    aggregates["committed_group_proxy_precision"] = precision
    aggregates["committed_group_proxy_recall"] = recall
    aggregates["committed_group_proxy_f1"] = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    if aggregates["required_edges"]:
        aggregates["edge_presence_and_order_recall"] = aggregates["required_edges_present_and_ordered"]/aggregates["required_edges"]
    manifest = {
        "status": "DEVELOPMENT_REGRESSION_ONLY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cases": len(outputs),
        "gold_rubric_approved": len(approved),
        "gold_rubric_pending": 50 - len(approved),
        "evaluation_scope": "Streamlit 최초 표시 상태: 모델 C + intent_rules + scope_guard; 명시된 원문에서만 답변 자동 추론; 후속 대화 미수행",
        "NOT_EVALUATED_AUTOMATICALLY": [
            "실제 사용자 후속 답변 후 최종 워크플로", "입력 파일의 생물학적 적합성", "추천 도구 실행 성공률", "추가 질문의 정답 여부",
        ],
        "IMPORTANT": "이미 오류 분석에 사용한 50문항이므로 독립 테스트 성능이 아닌 개발 회귀 진단입니다. 워크플로 rubric_approval도 별도로 검토·승인해야 합니다.",
        "file_hashes": {"app.py": sha256(projector.app_path), "workflow_engine.py": sha256(projector.engine_path),
                       "gold_csv": sha256(args.gold), "prediction_reference_csv": sha256(args.predictions),
                       "catalog": sha256(root / "configs" / "tool_catalog.json")},
        "development_diagnostics": aggregates,
    }
    (args.outdir / "workflow_step33_summary.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nSTEP33 초기 웹 화면 투영 평가 완료 (개발 회귀 진단, 독립 성능 아님)")
    print("워크플로 정답 승인:", len(approved), "/50")
    print("필요 도구 그룹 총합 / 화면 노출 / 기본·사용자 선택:",
          aggregates["required_groups"], aggregates["required_groups_displayed"],aggregates["required_groups_committed"])
    print("초기 기본·사용자 선택 도구의 그룹 정합성 참고 P/R/F1 (잠정):",
          "{:.4f} / {:.4f} / {:.4f}".format(
              aggregates["committed_group_proxy_precision"],
              aggregates["committed_group_proxy_recall"],
              aggregates["committed_group_proxy_f1"]))
    print("필수 연결 충족:",aggregates["required_edges_present_and_ordered"],"/",aggregates["required_edges"])
    print("금지 도구 화면 노출 문항:",aggregates["forbidden_displayed_cases"])
    print("금지 도구 기본·사용자 선택 문항:",aggregates["forbidden_committed_cases"])
    print("결과 파일:", (args.outdir / "workflow_step33_initial_projection_50.csv").resolve())
    print("결과 요약:", (args.outdir / "workflow_step33_summary.json").resolve())
    print("주의: 입력 조건·질문 적절성 및 실제 후속 대화는 사람이 검토해야 합니다.")


if __name__ == "__main__":
    main()
