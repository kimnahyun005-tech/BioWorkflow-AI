#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BioWorkflow AI STEP 33-2 - rerun development diagnostics with improved rules.

NO training happens here. Existing 50 cases have already been inspected during
system development; this is regression/development diagnostics, not a fresh
independent held-out benchmark.

Reads the ACTUAL pure decision functions from the installed src/app.py and
src/workflow_engine.py with Python AST, without running Streamlit UI. Therefore
this is a projection of the initial rendered web state, not browser automation,
not a completed follow-up conversation, and not execution of bioinformatics tools.

Usage (from project root):
 python src/evaluate_workflow_step33_2.py --self-test
 python src/evaluate_workflow_step33_2.py --predictions results/independent_eval/independent_predictions_50.csv --gold data/workflow_gold_step33.csv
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
    step_options = {}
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
            step_options[step["id"]] = list(step["tool_ids"])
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
    result["displayed_step_options"] = step_options
    result["displayed_tool_ids"] = list(dict.fromkeys(displayed_tools))
    result["committed_tool_ids"] = list(dict.fromkeys(committed_tools))
    result["conditional_tool_ids"] = list(dict.fromkeys(conditional_tools))
    result["prepared_tasks"] = preps
    result["displayed_edges"] = [
        [rule["before"], rule["after"]]
        for rule in projector.app["filtered_connections"](ordered, answers, catalog)
    ]
    return result



# ===========================================================================
# STEP 33-2: group-aware, selection-honest scoring
# ===========================================================================
# Terms used in outputs:
#   DISPLAYED: Any tool visible on the initial Streamlit page.
#   ACTIVE STEP: A card tagged '사용자 선택 단계' or '요청된 기본 단계'.
#   ACTIVE GROUP: Alternatives belonging to ONE active card (OR); not a final
#                 user commitment to every tool on that card.
#   EXPLICIT MENTION: A tool named literally in the *original user sentence*.
#   CONDITIONAL: A visible card that is not active yet.
# A group-aware proxy is not an end-to-end tool precision / recall / F1.


def parse_json_field(row: dict, key: str, rid: str):
    raw = (row.get(key) or '[]').strip()
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{rid}: {key}에 올바르지 않은 JSON: {exc}') from exc
    if not isinstance(obj, list):
        raise ValueError(f'{rid}: {key}는 JSON 배열이어야 합니다')
    return obj


def explicit_tool_ids(text: str, tool_ids: list[str], catalog: dict) -> list[str]:
    """Find *literal*, case-insensitive tool mentions; no semantic guessing.

    STRING is case-sensitive to avoid matching the ordinary English noun.
    Names like py3Dmol and PyMOL are kept distinct.
    """
    result = []
    for tool_id in tool_ids:
        name = str(catalog['tools'][tool_id].get('name') or tool_id)
        if tool_id == 'string':
            pattern, flags = r'(?<![A-Za-z0-9])STRING(?![A-Za-z0-9])', 0
        else:
            pattern, flags = (r'(?<![A-Za-z0-9])' + re.escape(name) +
                              r'(?![A-Za-z0-9])'), re.IGNORECASE
        if re.search(pattern, text, flags=flags):
            result.append(tool_id)
    return result


def enrich_projection(p: dict, text: str, catalog: dict, projector):
    """Recover individual CARD boundaries from the actual visible step IDs.

    The older script threw this information away by flattening tool IDs. This
    function also works with old saved CSV projections, without model files.
    """
    p = dict(p)
    answers = p.get('inferred_answers', {})
    step_index = {}
    for intent_id, intent in catalog['intents'].items():
        for step in intent['workflow_steps']:
            step_index[step['id']] = (intent_id, step)

    active_groups, conditional_groups = [], []
    for step_id in p.get('displayed_step_ids', []):
        if step_id not in step_index:
            raise ValueError(f'알 수 없는 STEP ID: {step_id}')
        label, step = step_index[step_id]
        status = projector.app['step_status'](label, step, answers)
        is_active = (status.startswith('사용자 선택 단계') or
                     status.startswith('요청된 기본 단계'))
        # STEP33-2 may narrow alternatives based on an explicit viewer/tool
        # preference; recover the actually rendered options, not the full
        # original catalog alternatives.
        ids = list(dict.fromkeys(
            p.get('displayed_step_options', {}).get(step_id, step['tool_ids'])
        ))
        named = explicit_tool_ids(text, ids, catalog)
        # If the user names a single alternative, regard THAT as evidence of
        # intent. It is still not a confirmed website selection.
        if len(ids) > 1 and len(named) == 1:
            scoring_options = named
        else:
            scoring_options = ids
        group = {
            'step_id': step_id, 'intent': label, 'status': status,
            'tool_options': ids, 'explicitly_named': named,
            'scoring_options': scoring_options,
            'unresolved_choice': len(scoring_options) > 1,
        }
        (active_groups if is_active else conditional_groups).append(group)

    # Integrity: the saved UI card inventory must agree with the catalog used
    # to reconstruct alternatives. Fail rather than silently mixing versions.
    reconstructed_displayed = set(
        tool for group in active_groups + conditional_groups
        for tool in group['tool_options']
    )
    if reconstructed_displayed != set(p['displayed_tool_ids']):
        raise ValueError(
            '화면 투영 CSV와 현재 카탈로그의 단계별 도구 구성이 다릅니다. '
            f'CSV={sorted(p["displayed_tool_ids"])}, '
            f'catalog={sorted(reconstructed_displayed)}'
        )
    if 'legacy_active_tool_ids_for_verification' in p:
        reconstructed_active = set(
            tool for group in active_groups for tool in group['tool_options']
        )
        if reconstructed_active != set(p['legacy_active_tool_ids_for_verification']):
            raise ValueError(
                '이전 웹 투영과 현재 단계 상태 계산이 다릅니다. '
                'src/app.py 파일이 변경되었는지 확인하십시오.'
            )

    p['active_step_groups'] = active_groups
    p['conditional_step_groups'] = conditional_groups
    p['active_single_tool_ids'] = list(dict.fromkeys(
        group['scoring_options'][0] for group in active_groups
        if len(group['scoring_options']) == 1
    ))
    p['active_unresolved_alternative_groups'] = [
        group for group in active_groups if group['unresolved_choice']
    ]
    p['active_explicitly_named_tool_ids'] = list(dict.fromkeys(
        tool for group in active_groups for tool in group['explicitly_named']
    ))
    p['active_tool_candidate_ids'] = list(dict.fromkeys(
        tool for group in active_groups for tool in group['tool_options']
    ))
    # DO NOT call these committed; a default single-tool card is not proof of
    # user selection or execution. Conditional cards remain mere exposure.
    return p


def maximum_group_matching(required_groups: list[list[str]],
                           candidate_groups: list[list[str]]):
    """One-to-one bipartite match: one UI card cannot fulfill two AND groups."""
    assigned = {}  # card idx -> required group idx

    def assign(gold_idx: int, seen: set[int]) -> bool:
        for card_idx, tools in enumerate(candidate_groups):
            if card_idx in seen or not set(required_groups[gold_idx]).intersection(tools):
                continue
            seen.add(card_idx)
            if card_idx not in assigned or assign(assigned[card_idx], seen):
                assigned[card_idx] = gold_idx
                return True
        return False

    for i in range(len(required_groups)):
        assign(i, set())
    return {gold_idx: card_idx for card_idx, gold_idx in assigned.items()}


def validate_gold(gold_rows, item_rows, catalog):
    expected = [f'T{i:03d}' for i in range(1, 51)]
    if len(gold_rows) != 50 or len(item_rows) != 50:
        raise ValueError('현재 평가 기준은 50행으로 구성되어 있습니다')
    if [x.get('id') for x in gold_rows] != expected:
        raise ValueError('gold CSV는 T001~T050 순서여야 합니다')
    if [x.get('id') for x in item_rows] != expected:
        raise ValueError('예측/투영 CSV는 T001~T050 순서여야 합니다')
    tools, intents = set(catalog['tools']), set(catalog['intents'])
    for gold in gold_rows:
        rid = gold['id']
        for name in ['required_tool_groups_json','optional_tool_groups_json']:
            groups = parse_json_field(gold, name, rid)
            for group in groups:
                if not isinstance(group, list) or not group or any(not isinstance(x, str) for x in group):
                    raise ValueError(f'{rid}: {name}은 비어있지 않은 도구 문자열 그룹 배열이어야 합니다')
                if set(group) - tools:
                    raise ValueError(f'{rid}: {name}에 등록되지 않은 도구가 있습니다: {set(group)-tools}')
        forb = parse_json_field(gold, 'forbidden_tool_ids_json', rid)
        if any(not isinstance(x, str) for x in forb) or set(forb) - tools:
            raise ValueError(f'{rid}: forbidden_tool_ids_json이 올바르지 않습니다')
        for name in ['required_edges_json','parallel_group_json','forbidden_edges_json']:
            pairs = parse_json_field(gold, name, rid)
            for pair in pairs:
                if not isinstance(pair,list) or len(pair) != 2 or any(x not in intents for x in pair):
                    raise ValueError(f'{rid}: {name}에 잘못된 분석 순서/라벨이 있습니다: {pair}')


def score_case(p: dict, gold: dict):
    """Group-aware INITIAL UI diagnostic, not actual final tool selection."""
    rid = gold['id']
    required = parse_json_field(gold, 'required_tool_groups_json', rid)
    optional = parse_json_field(gold, 'optional_tool_groups_json', rid)
    forb = set(parse_json_field(gold, 'forbidden_tool_ids_json', rid))
    req_edges = parse_json_field(gold, 'required_edges_json', rid)
    parallel = parse_json_field(gold, 'parallel_group_json', rid)
    forb_edges = parse_json_field(gold, 'forbidden_edges_json', rid)
    displayed = set(p['displayed_tool_ids'])
    active = p['active_step_groups']
    active_choices = [g['scoring_options'] for g in active]
    displayed_choices = [g['tool_options'] for g in active + p['conditional_step_groups']]

    match_active = maximum_group_matching(required, active_choices)
    match_displayed = maximum_group_matching(required, displayed_choices)
    matched_cards = set(match_active.values())
    # An unmatched active card is not an error when it is an explicitly allowed
    # optional step. Its alternatives form ONE group, not separate false positives.
    extra_groups = [
        g for i, g in enumerate(active)
        if i not in matched_cards and
        not any(set(g['scoring_options']).intersection(o) for o in optional)
    ]
    proxy_tp = len(match_active)
    proxy_fp = len(extra_groups)
    proxy_fn = len(required) - proxy_tp

    forb_displayed = sorted(displayed & forb)
    forb_active_exposed = sorted({
        tool for group in active for tool in group['tool_options'] if tool in forb
    })
    forb_active_unambiguous = sorted({
        g['scoring_options'][0] for g in active
        if len(g['scoring_options']) == 1 and g['scoring_options'][0] in forb
    })
    # If a forbidden candidate is in an unresolved OR bundle, the system may
    # show an unsuitable option but no selection of that option was observed.
    forb_active_unresolved = sorted({
        tool for group in active if group['unresolved_choice']
        for tool in group['scoring_options'] if tool in forb
    })

    edge_set = {tuple(x) for x in p['displayed_edges']}
    ordered = p['ordered_intents']
    hit_edges = sum(tuple(edge) in edge_set and all(x in ordered for x in edge)
                    and ordered.index(edge[0]) < ordered.index(edge[1])
                    for edge in req_edges)
    parallel_violations = [edge for edge in parallel if
        tuple(edge) in edge_set or tuple(reversed(edge)) in edge_set]
    forb_edges_present = [edge for edge in forb_edges if tuple(edge) in edge_set]
    return {
        'gold_required_group_count': len(required),
        'required_groups_displayed_hits': len(match_displayed),
        'required_groups_active_step_hits': proxy_tp,
        'active_step_group_proxy_tp': proxy_tp,
        'active_step_group_proxy_fp': proxy_fp,
        'active_step_group_proxy_fn': proxy_fn,
        'extra_active_step_groups': extra_groups,
        'unresolved_active_alternative_group_count': len(p['active_unresolved_alternative_groups']),
        'forbidden_displayed_tools': forb_displayed,
        'forbidden_active_candidate_tools': forb_active_exposed,
        'forbidden_active_unambiguous_tools': forb_active_unambiguous,
        'forbidden_active_unresolved_options': forb_active_unresolved,
        'gold_required_edge_count': len(req_edges),
        'required_edges_present_and_ordered': hit_edges,
        'parallel_constraints_pass': not parallel_violations,
        'forbidden_edges_present': forb_edges_present,
    }


def unpack_saved_projection(row: dict) -> dict:
    rid = row['id']
    fields = {
        'inferred_answers':'initial_inferred_answers_json',
        'ordered_intents':'actual_intents',
        'displayed_step_ids':'actual_displayed_steps_json',
        'displayed_tool_ids':'actual_displayed_tools_json',
        'displayed_edges':'actual_edges_json',
        'prepared_tasks':'preparation_tasks_json',
    }
    result = {}
    for target, source in fields.items():
        if source == 'actual_intents':
            result[target] = [x for x in row[source].split('|') if x]
        elif target == 'inferred_answers':
            result[target] = json.loads(row[source] or '{}')
        else:
            result[target] = parse_json_field(row, source, rid)
    result['next_question_key'] = row.get('next_question_key', '')
    if 'actual_committed_tools_json' in row:
        result['legacy_active_tool_ids_for_verification'] = parse_json_field(
            row, 'actual_committed_tools_json', rid
        )
    result['request_type'] = row['actual_request_type']
    return result


def render_results(rows, gold_rows, projector, catalog, output_dir: Path,
                   mode: str, hashes: dict):
    results = []
    aggregate = {
        'required_groups':0, 'required_groups_displayed':0,
        'required_groups_active_step':0,
        'active_step_group_proxy_tp':0, 'active_step_group_proxy_fp':0,
        'active_step_group_proxy_fn':0,
        'unresolved_alternative_groups':0,
        'forbidden_displayed_cases':0,
        'forbidden_active_candidate_cases':0,
        'forbidden_active_unambiguous_cases':0,
        'forbidden_active_unresolved_option_cases':0,
        'required_edges':0, 'required_edges_present_and_ordered':0,
        'parallel_violations':0, 'forbidden_edge_cases':0,
        'cases_without_workflow':0,
    }
    dump = lambda obj: json.dumps(obj, ensure_ascii=False)
    for row,gold in zip(rows,gold_rows):
        rid = row['id']
        proj = (unpack_saved_projection(row) if mode == 'saved_projection'
                else row['_live_projection'])
        proj = enrich_projection(proj, row['text'], catalog, projector)
        scored = score_case(proj,gold)
        aggregate['required_groups'] += scored['gold_required_group_count']
        aggregate['required_groups_displayed'] += scored['required_groups_displayed_hits']
        aggregate['required_groups_active_step'] += scored['required_groups_active_step_hits']
        for key in ['active_step_group_proxy_tp','active_step_group_proxy_fp','active_step_group_proxy_fn']:
            aggregate[key] += scored[key]
        aggregate['unresolved_alternative_groups'] += scored['unresolved_active_alternative_group_count']
        for k,v in [
            ('forbidden_displayed_cases','forbidden_displayed_tools'),
            ('forbidden_active_candidate_cases','forbidden_active_candidate_tools'),
            ('forbidden_active_unambiguous_cases','forbidden_active_unambiguous_tools'),
            ('forbidden_active_unresolved_option_cases','forbidden_active_unresolved_options'),
        ]:
            aggregate[k] += int(bool(scored[v]))
        aggregate['required_edges'] += scored['gold_required_edge_count']
        aggregate['required_edges_present_and_ordered'] += scored['required_edges_present_and_ordered']
        aggregate['parallel_violations'] += int(not scored['parallel_constraints_pass'])
        aggregate['forbidden_edge_cases'] += int(bool(scored['forbidden_edges_present']))
        aggregate['cases_without_workflow'] += int(not proj['displayed_tool_ids'])
        results.append({
            'id': rid, 'text': row['text'],
            'gold_request_type':row.get('gold_request_type',''),
            'actual_request_type':proj['request_type'],
            'gold_intents':row.get('gold_intents',''),
            'actual_intents':'|'.join(proj['ordered_intents']),
            'rubric_approval':gold.get('rubric_approval','pending'),
            'initial_inferred_answers_json':dump(proj['inferred_answers']),
            'next_question_key':proj['next_question_key'],
            'displayed_steps_json':dump(proj['displayed_step_ids']),
            'displayed_tools_json':dump(proj['displayed_tool_ids']),
            'active_step_groups_json':dump(proj['active_step_groups']),
            'conditional_step_groups_json':dump(proj['conditional_step_groups']),
            'active_single_tool_ids_json':dump(proj['active_single_tool_ids']),
            'active_unresolved_alternatives_json':dump(proj['active_unresolved_alternative_groups']),
            'explicitly_named_active_tools_json':dump(proj['active_explicitly_named_tool_ids']),
            'required_group_count':scored['gold_required_group_count'],
            'required_groups_displayed_hits':scored['required_groups_displayed_hits'],
            'required_groups_active_step_hits':scored['required_groups_active_step_hits'],
            'extra_active_step_groups_json':dump(scored['extra_active_step_groups']),
            'forbidden_displayed_tools_json':dump(scored['forbidden_displayed_tools']),
            'forbidden_active_candidate_tools_json':dump(scored['forbidden_active_candidate_tools']),
            'forbidden_active_unambiguous_tools_json':dump(scored['forbidden_active_unambiguous_tools']),
            'forbidden_active_unresolved_options_json':dump(scored['forbidden_active_unresolved_options']),
            'gold_edges_json':gold['required_edges_json'],
            'actual_edges_json':dump(proj['displayed_edges']),
            'required_edge_count':scored['gold_required_edge_count'],
            'required_edges_present_and_ordered':scored['required_edges_present_and_ordered'],
            'parallel_constraints_pass':scored['parallel_constraints_pass'],
            'forbidden_edges_present_json':dump(scored['forbidden_edges_present']),
            'preparation_tasks_json':dump(proj['prepared_tasks']),
            'manual_input_condition_check':'',
            'manual_question_appropriateness_check':'',
            'manual_tool_choice_check':'',
            'manual_order_check':'',
            'manual_comments':'',
        })
    a=aggregate
    a['displayed_required_group_coverage'] = (a['required_groups_displayed']/a['required_groups'] if a['required_groups'] else None)
    a['active_step_required_group_coverage'] = (a['required_groups_active_step']/a['required_groups'] if a['required_groups'] else None)
    tp,fp,fn=(a['active_step_group_proxy_tp'],a['active_step_group_proxy_fp'],a['active_step_group_proxy_fn'])
    a['active_step_group_proxy_precision'] = tp/(tp+fp) if tp+fp else 0.
    a['active_step_group_proxy_recall'] = tp/(tp+fn) if tp+fn else 0.
    q,r=a['active_step_group_proxy_precision'],a['active_step_group_proxy_recall']
    a['active_step_group_proxy_f1'] = 2*q*r/(q+r) if q+r else 0.
    a['required_edge_order_recall']=(a['required_edges_present_and_ordered']/a['required_edges'] if a['required_edges'] else None)
    output_dir.mkdir(parents=True,exist_ok=True)
    csv_output=output_dir/'workflow_step33_2_projection_50.csv'
    json_output=output_dir/'workflow_step33_2_summary.json'
    save_csv(csv_output,results)
    approved=sum(x.get('rubric_approval','').strip().lower()=='approved' for x in gold_rows)
    report={
        'status':'DEVELOPMENT_REGRESSION_ONLY',
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'cases':len(results),
        'source_mode':mode,
        'rubric_approved':approved,
        'rubric_pending':len(results)-approved,
        'evaluation_scope':'STEP33-2 후처리 적용 후 최초 Streamlit 웹 상태(단계·대안 구분); 후속 대화 및 실제 실행 아님',
        'CRITICAL_INTERPRETATION':(
            'ACTIVE STEP은 웹이 요청된 기본 또는 사용자 선택으로 표시한 카드입니다. '
            '대안 도구 그룹은 하나의 OR 카드입니다. 사용자가 그 도구들을 전부 선택/실행한 것이 아닙니다. '
            'proxy precision/recall/F1은 도구 정확도가 아닌 그룹 단위 임시 정합성 지표입니다.'
        ),
        'ALTERNATIVE_HANDLING':(
            '원문에서 특정 도구 이름이 한 개 명시된 대안 묶음은 해당 도구를 우선 후보로 집계합니다. '
            '실제 웹 UI에서 그 도구를 최종 선택했다는 뜻이 아니며, 다른 대안의 화면 노출은 별도 기록합니다.'
        ),
        'NOT_EVALUATED':[
            '후속 대화 답변 이후 최종 도구 선택',
            '실제 도구 실행/입력 파일 품질',
            '도구 대안의 생물학적 적합성',
            '전체 질문의 타당성',
        ],
        'IMPORTANT':'50문항은 이미 규칙 개발에 사용했고 rubric_approval 50개가 pending이므로 공식 최종 점수가 아닙니다. 기존 결과와의 차이는 개발 데이터 회귀 진단입니다.',
        'hashes':hashes,
        'development_diagnostics':a,
    }
    json_output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'STEP 33-2 {len(results)}문항 개발 회귀 진단 완료 (독립 평가 아님)')
    print(f'정답 기준 검토: {approved}/{len(results)}')
    print(f"필수 도구 그룹 화면 표시: {a['required_groups_displayed']}/{a['required_groups']}")
    print(f"필수 도구 그룹 활성 단계: {a['required_groups_active_step']}/{a['required_groups']}")
    print(f"활성 단계 그룹 proxy P/R/F1: {a['active_step_group_proxy_precision']:.4f} / {a['active_step_group_proxy_recall']:.4f} / {a['active_step_group_proxy_f1']:.4f}")
    print('최초 화면의 미결정 OR 대안 묶음:',a['unresolved_alternative_groups'])
    print('금지 도구 화면 노출 문항:',a['forbidden_displayed_cases'])
    print('금지 도구가 활성 단계에 포함된 문항:',a['forbidden_active_candidate_cases'])
    print('실제 도구 선택 확정/실행 성공 여부는 자동 측정하지 않았습니다.')
    print('CSV:',csv_output.resolve())
    print('JSON:',json_output.resolve())
    return report,results


def self_test(root:Path, app=None, engine=None, catalog=None):
    projector=load_ui_projector(root, app, engine)
    catalog_file=Path(catalog) if catalog else root/'configs'/'tool_catalog.json'
    c=json.loads(catalog_file.read_text(encoding='utf-8'))
    cases=[
        ('완료된 MD',
         '도킹이랑 MD 시뮬레이션은 이미 끝났어. 저장된 trajectory와 topology 파일로 RMSD만 계산하고 싶은데 어떤 툴이 필요해?',
         {'request_type':'SPECIFIC_TASK','intent_labels':['MD'],'completed_subtasks':['MD_SIMULATION']},
         {'must':['mdanalysis'],'not':['openmm']}),
        ('PyMOL 명시',
         '도킹은 수행하지 않고 PyMOL에서 단백질 입체구조 그림만 저장하겠습니다.',
         {'request_type':'SPECIFIC_TASK','intent_labels':['STRUCTURE_VIS']},
         {'must':['pymol'],'not':['autodock_vina']}),
        ('미지원',
         'ATAC-seq 데이터에서 염색질 접근성 피크를 찾고 싶습니다.',
         {'request_type':'OUT_OF_SCOPE','intent_labels':[]},
         {'must':[],'not':['pymol','py3dmol']}),
    ]
    for title,text_value,pred,checks in cases:
        p=enrich_projection(project_initial_web(text_value,pred,c,projector),text_value,c,projector)
        for tool in checks['must']: assert tool in p['active_single_tool_ids'],(title,tool,p)
        for tool in checks['not']: assert tool not in p['displayed_tool_ids'],(title,tool,p)
        print('PASS:',title)
    base={'displayed_tool_ids':['pymol','py3dmol'],'displayed_edges':[], 'ordered_intents':['STRUCTURE_VIS']}
    # One active card with two tools must NOT count as two selected tools.
    mixed={**base,'active_step_groups':[{'step_id':'STRUCTURE_VIS_01','tool_options':['pymol','py3dmol'],
                 'scoring_options':['pymol','py3dmol'],'unresolved_choice':True}],
           'conditional_step_groups':[], 'active_unresolved_alternative_groups':[{'step_id':'STRUCTURE_VIS_01'}]}
    gold={'id':'FAKE','required_tool_groups_json':'[["pymol","py3dmol"]]',
          'optional_tool_groups_json':'[]','forbidden_tool_ids_json':'["pymol"]',
          'required_edges_json':'[]','parallel_group_json':'[]','forbidden_edges_json':'[]'}
    score=score_case(mixed,gold)
    assert (score['active_step_group_proxy_tp'],score['active_step_group_proxy_fp']) == (1,0),score
    assert score['forbidden_active_unambiguous_tools']==[],score
    assert score['forbidden_active_unresolved_options']==['pymol'],score
    print('PASS: 대안 2개를 하나의 OR 그룹으로 계산, 금지된 대안 노출과 확정 구분')
    # One card covering two AND requirements must not be double-counted.
    assert len(maximum_group_matching([['pymol'],['py3dmol']],[['pymol','py3dmol']])) == 1
    print('PASS: 하나의 활성 카드를 필수 AND 그룹 두 개로 중복 집계하지 않음')
    print('PASS: STEP 33-2 evaluator 5 checks (no model files required)')


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--self-test',action='store_true')
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    cli.add_argument('--app',type=Path,default=None)
    cli.add_argument('--engine',type=Path,default=None)
    cli.add_argument('--catalog',type=Path,default=None)
    cli.add_argument('--predictions',type=Path,default=Path('results/independent_eval/independent_predictions_50.csv'))
    cli.add_argument('--from-projection',type=Path,default=None,
                     help='기존 STEP33 투영 CSV를 모델 로딩 없이 재채점 (권장)')
    cli.add_argument('--gold',type=Path,default=Path('data/workflow_gold_step33.csv'))
    cli.add_argument('--outdir',type=Path,default=Path('results/workflow_step33_2'))
    cli.add_argument('--require-approved',action='store_true')
    args=cli.parse_args()
    root=args.root.resolve()
    if args.from_projection:
        raise SystemExit(
            "STEP33-2는 새 후처리 결과를 다시 계산해야 합니다. "
            "이전 --from-projection 파일은 사용하지 말고 --predictions와 --gold로 실행하십시오."
        )
    if args.self_test:
        self_test(root,args.app,args.engine,args.catalog)
        return

    c_path=args.catalog or root/'configs'/'tool_catalog.json'
    catalog=json.loads(Path(c_path).read_text(encoding='utf-8'))
    projector=load_ui_projector(root,args.app,args.engine)
    gold_rows=load_csv(args.gold)
    if args.from_projection:
        items=load_csv(args.from_projection)
        mode='saved_projection'
        hashes={
            'input_projection':sha256(args.from_projection),
            'gold_csv':sha256(args.gold),
            'app.py':sha256(projector.app_path),
            'workflow_engine.py':sha256(projector.engine_path),
            'step33_2_rules':sha256(root/'src'/'intent_refinement_step33_2.py'),
            'catalog':sha256(Path(c_path)),
        }
        print('기존 STEP33 화면 투영 재채점: 모델 파일 재실행 없이 진행합니다.')
        old_summary = args.from_projection.parent / 'workflow_step33_summary.json'
        if old_summary.is_file():
            previous = json.loads(old_summary.read_text(encoding='utf-8'))
            old_hashes = previous.get('file_hashes', {})
            differences = []
            for name,new_name in [('app.py','app.py'),('workflow_engine.py','workflow_engine.py'),
                                  ('catalog','catalog')]:
                if old_hashes.get(name) and old_hashes[name] != hashes[new_name]:
                    differences.append(name)
            if differences:
                print('주의: 지난 평가 시점과 파일 해시가 다릅니다:', ', '.join(differences))
                print('각 단계의 도구 구성 및 활성 상태가 일치하는지 검증 후 재집계합니다.')
    else:
        sys.path.insert(0,str(root/'src'))
        try:
            from workflow_engine import load_resources, predict_request
            from intent_rules import refine_intents
            from scope_guard import apply_scope_guard
            from intent_refinement_step33_2 import refine_workflow_intents
        except Exception as exc:
            raise SystemExit('STEP30~32 모듈을 가져오지 못했습니다: '+str(exc)) from exc
        catalog,type_model,intent_model,encoder=load_resources()
        reference=load_csv(args.predictions)
        validate_gold(gold_rows,reference,catalog)
        items=[]
        for row in reference:
            text_value=row['text'].strip()
            raw=predict_request(text_value,type_model,intent_model,encoder)
            prediction=refine_workflow_intents(
                text_value, apply_scope_guard(text_value, refine_intents(text_value, raw))
            )
            projected=project_initial_web(text_value,prediction,catalog,projector)
            items.append({**row,'_live_projection':projected})
        mode='live_model_step33_2_development'
        hashes={
            'gold_csv':sha256(args.gold),
            'reference_predictions_csv':sha256(args.predictions),
            'app.py':sha256(projector.app_path),
            'workflow_engine.py':sha256(projector.engine_path),
            'catalog':sha256(Path(c_path)),
        }
    validate_gold(gold_rows,items,catalog)
    approved=sum(x.get('rubric_approval','').strip().lower()=='approved' for x in gold_rows)
    if args.require_approved and approved!=50:
        raise SystemExit(f'워크플로 정답 미승인 문항: {50-approved}개. 원본 정답을 검토하십시오.')
    render_results(items,gold_rows,projector,catalog,args.outdir,mode,hashes)


if __name__=='__main__':
    main()
