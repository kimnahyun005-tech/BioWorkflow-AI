"""STEP38 retrospective DEVELOPMENT audit; never an independent test.

Reads the frozen STEP35 archived classification and the unchanged Gold CSVs.
NEVER writes to STEP35's results, approval files, model files, or freeze manifest.
The code intentionally distinguishes visible, active, and unresolved-OR tools.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from evaluate_step36_development import replay, FROZEN_CLASSIFICATION_SHA256
from step35_projector import load_ui, reset_seed, project, maximum_group_matching
from evaluate_step35_holdout import evaluate_dialogue_scenarios


def read_csv(p):
    with Path(p).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def j(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


def parse(s, default):
    return json.loads(s) if s else default


def project_result_to_fields(p):
    return {
        'visible_candidate_tool_ids_json': j(p['visible_tool_ids']),
        'active_step_tool_groups_json': j(p['active_tool_groups']),
        'active_tool_candidate_ids_json': j(p['active_tool_candidate_ids']),
        'unambiguous_active_tool_ids_json': j(p['unambiguous_active_tool_ids']),
        'unresolved_active_OR_groups_json': j(p['unresolved_active_alternative_groups']),
        'tool_selection_status': 'NOT_A_USER_EXECUTION_OR_TOOL_LEVEL_CONFIRMATION',
    }


def annotate_dialogue(row):
    cards = parse(row['final_cards_json'], [])
    active = [c for c in cards if c['active']]
    p = {
        'visible_tool_ids': sorted({v for c in cards for v in c['tool_options']}),
        'active_tool_groups': [c['tool_options'] for c in active],
        'active_tool_candidate_ids': sorted({v for c in active for v in c['tool_options']}),
        'unambiguous_active_tool_ids': sorted({c['tool_options'][0] for c in active if len(c['tool_options']) == 1}),
        'unresolved_active_alternative_groups': [c['tool_options'] for c in active if len(c['tool_options']) > 1],
    }
    assert sorted(parse(row['final_tools_json'], [])) == p['visible_tool_ids'], '레거시 final_tools_json과 화면 후보 목록 불일치'
    return {
        'scenario_id': row['scenario_id'],
        'source_id': row['source_id'],
        'status': row['status'],
        'actual_type': row['actual_type'],
        'questions_json': row['questions_json'],
        'issues_json': row['issues_json'],
        **project_result_to_fields(p),
        'note': 'unambiguous_active=단일 후보가 표시된 활성 단계. 사용자 최종 실행·생물학적 타당성은 미검증',
    }


def run(classification, gold, scenarios, out):
    classification = Path(classification)
    actual = hashlib.sha256(classification.read_bytes()).hexdigest()
    if actual != FROZEN_CLASSIFICATION_SHA256:
        raise ValueError('STEP35 원본 모델 예측 파일의 해시가 일치하지 않습니다. 저장 결과를 수정하지 마십시오.')
    old = read_csv(classification)
    gold_rows = read_csv(gold)
    scenario_rows = read_csv(scenarios)
    if len(old) != 64 or len(gold_rows) != 64 or len(scenario_rows) != 12:
        raise ValueError('STEP35의 64문항, 12대화 원본이 필요합니다.')
    if [x['id'] for x in old] != [x['id'] for x in gold_rows]:
        raise ValueError('분류와 골드 문항 ID 순서 불일치')
    for raw, g in zip(old, gold_rows):
        if raw['text'] != g['text']:
            raise ValueError(f"{g['id']}: 저장 예측의 질문과 Gold 원문이 다릅니다")

    from json import loads
    from step35_gold_validation import validate_gold_semantics, validate_dialogue_bindings
    validate_gold_semantics(gold_rows)
    validate_dialogue_bindings(scenario_rows, gold_rows)
    catalog = loads((ROOT / 'configs' / 'tool_catalog.json').read_text(encoding='utf-8'))
    ui = load_ui(ROOT)
    outputs = {'C_full_pipeline': []}
    case_rows = []
    for frozen, g in zip(old, gold_rows):
        pred = replay(frozen)
        outputs['C_full_pipeline'].append(pred)
        ordered = reset_seed(ui, frozen['text'], pred, catalog)
        p = project(ui, ordered, pred, catalog, dict(ui.session.bio_answers))
        required = parse(g['required_tool_groups_json'], [])
        match_visible = maximum_group_matching(required, p['cards'])
        match_active = maximum_group_matching(required, [c for c in p['cards'] if c['active']])
        case_rows.append({
            'id': g['id'], 'gold_request_type': g['request_type'],
            'frozen_model_C_request_type': frozen['C_type'],
            'step38_replay_request_type': pred['request_type'],
            'type_correct': int(pred['request_type'] == g['request_type']),
            'gold_intents': g['intent_labels'],
            'replay_intents': '|'.join(sorted(pred.get('intent_labels', []))),
            'required_groups': len(required),
            'required_groups_visible': match_visible,
            'required_groups_active': match_active,
            'inferred_answers_json': j(p['inferred_answers']),
            **project_result_to_fields(p),
        })

    dialogue_legacy, turns = evaluate_dialogue_scenarios(scenario_rows, gold_rows, outputs, catalog)
    dialogue = [annotate_dialogue(r) for r in dialogue_legacy]
    total_gold_groups = sum(int(r['required_groups']) for r in case_rows)
    total_visible = sum(int(r['required_groups_visible']) for r in case_rows)
    total_active = sum(int(r['required_groups_active']) for r in case_rows)
    type_correct = sum(int(r['type_correct']) for r in case_rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'step38_request_types_DEVELOPMENT.csv', case_rows)
    write_csv(out / 'step38_dialogue_tool_status_DEVELOPMENT.csv', dialogue)
    write_csv(out / 'step38_dialogue_turns_DEVELOPMENT.csv', turns)
    summary = {
        'status': 'STEP38_DEVELOPMENT_REGRESSION_ONLY',
        'warning': '기존 STEP35 64문항과 12대화를 분석한 후 규칙을 수정했습니다. 100% 수치를 독립 성능이라고 발표하면 안 됩니다.',
        'model_execution': 'ARCHIVED_FROZEN_MODEL_C_PREDICTIONS_REPLAYED; NO_MODEL_LOADED',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'cases': len(case_rows), 'type_correct_development': type_correct,
        'type_total': len(case_rows),
        'required_groups_visible': total_visible, 'required_groups_active': total_active,
        'required_groups_total': total_gold_groups,
        'dialogue_pass': sum(row['status'] == 'PASS' for row in dialogue),
        'dialogue_total': len(dialogue),
        'unresolved_active_OR_groups': sum(len(parse(r['unresolved_active_OR_groups_json'], [])) for r in dialogue),
        # Explicit scope-specific counts. Older 'unresolved_active_OR_groups'
        # means dialogue-only; preserve it for existing comparison scripts.
        'holdout_unresolved_active_OR_group_count': sum(
            len(parse(r['unresolved_active_OR_groups_json'], [])) for r in case_rows),
        'holdout_unresolved_active_OR_case_ids': [
            r['id'] for r in case_rows if parse(r['unresolved_active_OR_groups_json'], [])],
        'dialogue_unresolved_active_OR_group_count': sum(
            len(parse(r['unresolved_active_OR_groups_json'], [])) for r in dialogue),
        'dialogue_unresolved_active_OR_scenario_ids': [
            r['scenario_id'] for r in dialogue if parse(r['unresolved_active_OR_groups_json'], [])],
        'holdout_conditional_visible_but_not_active_case_ids': [
            r['id'] for r in case_rows
            if set(parse(r['visible_candidate_tool_ids_json'], []))
            - set(parse(r['active_tool_candidate_ids_json'], []))],

        'conditional_visible_but_not_active_examples': {
            r['scenario_id']: sorted(set(parse(r['visible_candidate_tool_ids_json'], [])) - set(parse(r['active_tool_candidate_ids_json'], [])))
            for r in dialogue if set(parse(r['visible_candidate_tool_ids_json'], [])) - set(parse(r['active_tool_candidate_ids_json'], []))
        },
        'reference_classification_sha256': actual,
        'gold_sha256': hashlib.sha256(Path(gold).read_bytes()).hexdigest(),
        'dialogue_sha256': hashlib.sha256(Path(scenarios).read_bytes()).hexdigest(),
        'not_evaluated': ['user tool-level selection', 'live browser usage', 'real bioinformatics tool execution', 'new independent generalization'],
    }
    (out / 'step38_summary_DEVELOPMENT.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"STEP38 개발 회귀: 요청 유형 {type_correct}/{len(case_rows)} | 필수 표시 {total_visible}/{total_gold_groups} | 필수 활성 {total_active}/{total_gold_groups} | 대화 {summary['dialogue_pass']}/{len(dialogue)}")
    print(f"미확정 OR 그룹: 64문항 전체 {summary['holdout_unresolved_active_OR_group_count']}개 / 12대화 {summary['dialogue_unresolved_active_OR_group_count']}개. 최초 STEP35 결과·manifest 변경 없음.")
    return summary


def main():
    ap = argparse.ArgumentParser(description='STEP38 development regression ONLY; no independent evaluation')
    ap.add_argument('--classification', default=str(ROOT / 'results/step35_holdout/step35_classification_64.csv'))
    ap.add_argument('--gold', default=str(ROOT / 'data/step35_holdout_64.csv'))
    ap.add_argument('--scenarios', default=str(ROOT / 'data/step35_dialogue_12.csv'))
    ap.add_argument('--out', default=str(ROOT / 'results/step38_development'))
    args = ap.parse_args()
    run(args.classification, args.gold, args.scenarios, args.out)


if __name__ == '__main__':
    main()
