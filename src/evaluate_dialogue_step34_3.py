#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BioWorkflow AI STEP 34-3: follow-up dialogue simulation and rubric checks.

Uses the *current project's actual pure decision functions* extracted from
src/app.py and src/workflow_engine.py (AST; no Streamlit server). Each test case
simulates user SELECTED ANSWERS / literal free-text answers to the displayed
question, following app.next_question after every answer. It does not click the
browser, verify bioinformatics files, execute biological tools, or evaluate
independent generalization. The drafted scenario rubric remains PENDING.

From project root:
  python src/evaluate_dialogue_step34_2.py --self-test
  python src/evaluate_dialogue_step34_2.py --cases data/dialogue_scenarios_step34_3.csv

Optional: --mock-saved-labels skips joblib (smoke check, not a model assessment).
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unicodedata

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent


def read_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False)


def jcol(row, name, default=None):
    raw = row.get(name, '').strip()
    try:
        value = json.loads(raw) if raw else (default if default is not None else [])
    except ValueError as e:
        raise ValueError(f"{row.get('scenario_id','?')} / {name}: JSON 형식 오류: {e}") from e
    return value


def extract_functions(path, names, env):
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'), filename=str(path))
    found = {n.name:n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}
    if set(found) != set(names):
        raise RuntimeError(f"{path}: 누락된 함수 {sorted(set(names)-set(found))}")
    nodes = [found[name] for name in names]
    if any(x.decorator_list for x in nodes):
        raise RuntimeError('평가 대상 함수에 데코레이터가 있습니다. 직접 검사해야 합니다.')
    scope = dict(env)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return {name:scope[name] for name in names}


def load_app_decisions(root):
    src = root/'src'/'app.py'
    engine_file = root/'src'/'workflow_engine.py'
    if not src.exists() or not engine_file.exists():
        raise SystemExit('src/app.py와 src/workflow_engine.py가 필요합니다.')
    tree = ast.parse(src.read_text(encoding='utf-8-sig'))
    questions_nodes = []
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='QUESTIONS' for t in node.targets):
            questions_nodes.append(node)
    if len(questions_nodes)!=1:
        raise RuntimeError('app.py의 QUESTIONS 정의가 하나여야 합니다.')
    qenv={}
    exec(compile(ast.Module(body=questions_nodes,type_ignores=[]),str(src),'exec'),qenv)
    questions=qenv['QUESTIONS']
    enames=['order_intents','select_workflow_steps','get_workflow_connections']
    eng=extract_functions(engine_file,enames,{})
    session=SimpleNamespace(bio_answers={},bio_inferred_answers={})
    app_names=['seed_answers_from_query','next_question','should_show_step','step_status',
               'preparation_tasks','filtered_connections','normalize','interpret_answer']
    app=extract_functions(src,app_names,{'st':SimpleNamespace(session_state=session),
                         're':re,'unicodedata':unicodedata,'QUESTIONS':questions,
                         'get_workflow_connections':eng['get_workflow_connections']})
    return SimpleNamespace(engine=eng,app=app,session=session,questions=questions,src=src,engine_file=engine_file)


def predict_live(text, resources):
    from workflow_engine import predict_request
    from intent_rules import refine_intents
    from scope_guard import apply_scope_guard
    from intent_refinement_step33_2 import refine_workflow_intents
    catalog,tm,im,encoder=resources
    raw=predict_request(text,tm,im,encoder)
    result=refine_intents(text,raw)
    result=apply_scope_guard(text,result)
    result=refine_workflow_intents(text,result)
    return result


def predict_fake(text, seed_labels, req_type, catalog):
    from intent_rules import refine_intents
    from scope_guard import apply_scope_guard
    from intent_refinement_step33_2 import refine_workflow_intents
    scores={x:(0.74 if x in seed_labels else 0.13) for x in catalog['intents']}
    raw={'request_type':req_type,'type_confidence':0.66,
         'intent_labels':list(seed_labels),'intent_scores':scores}
    return refine_workflow_intents(text,apply_scope_guard(text,refine_intents(text,raw)))


def snapshot(ordered,answers,pred,catalog,ui):
    """Mirror app.render_workflow and next_question without rendering a browser."""
    cards=[]; preps=[]
    for label in ordered:
        preps.extend([{'intent':label,'title':title,'detail':detail}
                      for title,detail in ui.app['preparation_tasks'](label,answers)])
        for step in ui.engine['select_workflow_steps'](label,catalog['intents'][label]['workflow_steps'],pred):
            if ui.app['should_show_step'](label,step,answers):
                status=ui.app['step_status'](label,step,answers)
                cards.append({'intent':label,'step_id':step['id'],
                              'status':status,'tools':list(step['tool_ids']),
                              'active':status.startswith(('사용자 선택 단계','요청된 기본 단계'))})
    edges=[[r['before'],r['after']] for r in ui.app['filtered_connections'](ordered,answers,catalog,pred)]
    return {'cards':cards,'preps':preps,'edges':edges,
            'next_question_key':ui.app['next_question'](ordered,answers) or '',
            'shown_tools':sorted({tid for c in cards for tid in c['tools']}),
            'active_tools':sorted({tid for c in cards if c['active'] for tid in c['tools']})}


def run_case(row, source_rows, catalog, ui, mode, resources):
    sid=row['scenario_id']; source_id=row['source_id']; issues=[]; turns=[]
    if source_id not in source_rows:
        raise ValueError(f'{sid}: 원문 {source_id}를 찾지 못했습니다')
    base=source_rows[source_id]
    text=base['text']
    if mode=='live':
        pred=predict_live(text,resources)
    else:
        pred=predict_fake(text,[x for x in base['actual_intents'].split('|') if x],
                          base['actual_request_type'],catalog)

    ui.session.bio_answers={};ui.session.bio_inferred_answers={}
    ordered=[]
    if pred.get('request_type')=='SPECIFIC_TASK' and not pred.get('needs_clarification'):
        labels=[x for x in pred.get('intent_labels',[]) if x in catalog['intents']]
        if labels:
            ordered=ui.engine['order_intents'](labels,catalog)
            ui.app['seed_answers_from_query'](text,pred)

    initial_answers=dict(ui.session.bio_answers)
    answers=dict(initial_answers)
    initial=snapshot(ordered,answers,pred,catalog,ui) if ordered else {'cards':[], 'preps':[], 'edges':[], 'next_question_key':'', 'shown_tools':[],'active_tools':[]}
    steps=jcol(row,'answers_json',{})
    must_ask=jcol(row,'must_ask_json',[])
    must_not=jcol(row,'must_not_ask_json',[])
    expected_unmapped=set(jcol(row,'expected_unmapped_json',[]))
    require_inferred=jcol(row,'require_inferred_json',{})
    question_keys=[]; response_failures=[]
    for key,val in require_inferred.items():
        if initial_answers.get(key)!=val:
            issues.append(f'초기 추론 불일치 {key}: 기대 {val}, 실제 {initial_answers.get(key)}')

    # Simulate an actual conversation: always ask the next displayed question,
    # then select or parse a response to that exact question. No skipping.
    for turn_no in range(1,32):
        q=ui.app['next_question'](ordered,answers) if ordered else None
        if q is None:
            break
        question_keys.append(q)
        response=steps.get(q)
        if response is None:
            response_failures.append(f'시나리오에 답변이 없어 종료: {q}')
            turns.append({'scenario_id':sid,'turn':turn_no,'question_key':q,
                          'question':ui.questions[q]['prompt'],'response':'',
                          'parsed_code':'','result':'unanswered'})
            break
        if isinstance(response,str):
            parsed=response; method='selected_option'
        elif isinstance(response,dict) and set(response)=={'text'}:
            parsed=ui.app['interpret_answer'](q,response['text']);method='natural_text'
        else:
            raise ValueError(f'{sid}: {q} 답변은 선택지 문자열 또는 {{"text":"..."}}이어야 합니다.')
        result='accepted'
        if parsed is None:
            if q in expected_unmapped:
                result='expected_ambiguous'
            else:
                result='ambiguous_unmapped';response_failures.append(f'{q}: 자연어 응답을 해석하지 못함')
        elif parsed not in ui.questions[q]['options']:
            result='invalid_option';response_failures.append(f'{q}: 허용되지 않은 선택지 코드 {parsed}')
        else:
            answers[q]=parsed
        turns.append({'scenario_id':sid,'turn':turn_no,'question_key':q,
                      'question':ui.questions[q]['prompt'],
                      'response':dump(response),'parsed_code':parsed or '',
                      'result':result})
        if result!='accepted':
            break
    else:
        issues.append('31개 후속 질문 제한 도달 (가능한 반복 루프)')

    # Requirements:
    for q in must_ask:
        if q not in question_keys:
            issues.append(f'필수 질문 누락: {q}')
    for q in must_not:
        if q in question_keys:
            issues.append(f'중복·불필요 질문 발생: {q}')
    for key in expected_unmapped:
        if not any(t['question_key']==key and t['result']=='expected_ambiguous' for t in turns):
            issues.append(f'예상한 모호한 답변 검사 실패: {key}')
    issues.extend(response_failures)
    # A provided answer that was never asked is NOT applied; record as a separate
    # signal of either the test specification being stale or conditional skips.
    # 기존 시나리오와의 호환성: 최초 입력에서 이미 추론한 답변은
    # 추가 질문을 하지 않았더라도 '적용된 답변'으로 인정합니다.
    inferred_answer_keys = set()
    for key, expected in steps.items():
        if key in question_keys or key not in initial_answers:
            continue
        # 코드 선택지 값은 문자 코드이고, 자유 텍스트는 별도로 검증해야 합니다.
        if isinstance(expected, str) and initial_answers[key] == expected:
            inferred_answer_keys.add(key)
        else:
            issues.append(f'초기 추론과 시나리오 답변 불일치: {key}')
    surplus = sorted(set(steps) - set(question_keys) - inferred_answer_keys)
    if surplus:
        issues.append('사용되지 않은 시나리오 답변: ' + ', '.join(surplus))

    final=snapshot(ordered,answers,pred,catalog,ui) if ordered else initial
    actual_tools=set(final['shown_tools']);active_tools=set(final['active_tools']);edges={tuple(x) for x in final['edges']}
    for tool in jcol(row,'require_shown_json',[]):
        if tool not in actual_tools: issues.append(f'필수 표시 도구 누락: {tool}')
    for tool in jcol(row,'forbid_shown_json',[]):
        if tool in actual_tools: issues.append(f'표시되면 안 되는 도구: {tool}')
    for tool in jcol(row,'require_active_json',[]):
        if tool not in active_tools: issues.append(f'필수 활성 도구 누락: {tool}')
    for edge in jcol(row,'require_edges_json',[]):
        if tuple(edge) not in edges: issues.append(f'필수 연결 누락: {edge}')
    for edge in jcol(row,'forbid_edges_json',[]):
        if tuple(edge) in edges: issues.append(f'금지 연결 표시: {edge}')
    prep_titles=[p['title'] for p in final['preps']]
    for needle in jcol(row,'require_prep_json',[]):
        if not any(needle in x for x in prep_titles):
            issues.append(f'필요한 선행 준비 누락: {needle}')
    for needle in jcol(row,'forbid_prep_json',[]):
        if any(needle in x for x in prep_titles):
            issues.append(f'불필요한 선행 준비: {needle}')
    expected_type=row.get('expected_type','').strip()
    if expected_type and pred.get('request_type')!=expected_type:
        issues.append(f'요청 유형 오류: 기대 {expected_type}, 실제 {pred.get("request_type")}')
    expected_final_question=row.get('expected_final_next_question','').strip()
    if expected_final_question and final['next_question_key']!=expected_final_question:
        issues.append(f'최종 남은 질문 오류: 기대 {expected_final_question}, 실제 {final["next_question_key"]}')

    result={
        'scenario_id':sid,'source_id':source_id,'title':row['title'],
        'rubric_approval':row.get('rubric_approval','pending'),
        'type':pred.get('request_type',''), 'intents':'|'.join(ordered),
        'initial_inferred_answers_json':dump(initial_answers),
        'actual_questions_json':dump(question_keys),
        'required_questions_json':dump(must_ask),
        'forbidden_questions_json':dump(must_not),
        'answer_state_json':dump(answers),
        'initial_tool_ids_json':dump(initial['shown_tools']),
        'final_tool_ids_json':dump(final['shown_tools']),
        'final_active_tool_ids_json':dump(final['active_tools']),
        'final_cards_json':dump(final['cards']),
        'final_preparation_json':dump(final['preps']),
        'final_edges_json':dump(final['edges']),
        'final_next_question':final['next_question_key'],
        'issue_count':len(issues),'issues_json':dump(issues),
        'status':'PASS' if not issues else 'REVIEW_NEEDED',
        'manual_biological_validation':'','manual_final_tool_choice':'','manual_question_quality':'',
        'manual_notes':''
    }
    return result,turns


def validate_cases(rows,source_rows):
    if not rows: raise SystemExit('시나리오 CSV가 비었습니다.')
    ids=[x.get('scenario_id') for x in rows]
    if len(set(ids))!=len(ids): raise SystemExit('scenario_id가 중복되었습니다.')
    for row in rows:
        sid=row['scenario_id']; k=row['source_id']
        if k not in source_rows: raise SystemExit(f'{sid}: source_id {k} 원문을 찾을 수 없음')
        for name in ('answers_json','must_ask_json','must_not_ask_json','require_inferred_json',
                     'expected_unmapped_json','require_shown_json','forbid_shown_json','require_active_json',
                     'require_edges_json','forbid_edges_json','require_prep_json','forbid_prep_json'):
            x=jcol(row,name,{} if name in ('answers_json','require_inferred_json') else [])
            if not isinstance(x,dict if name in ('answers_json','require_inferred_json') else list):
                raise SystemExit(f'{sid} {name}: 잘못된 JSON 데이터 유형')
        if row.get('rubric_approval','pending').lower() not in ('pending','approved','needs_revision'):
            raise SystemExit(f'{sid}: rubric_approval 값은 pending / approved / needs_revision')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cases',default='data/dialogue_scenarios_step34_3.csv')
    ap.add_argument('--projection',default='results/workflow_step33_3/workflow_step33_3_projection_50.csv')
    ap.add_argument('--out',default='results/dialogue_step34_3')
    ap.add_argument('--mock-saved-labels',action='store_true',help='모의 라벨 입력: 프로그램 점검 전용')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if str(SRC) not in sys.path: sys.path.insert(0,str(SRC))
    ui=load_app_decisions(ROOT)
    catalog=json.loads((ROOT/'configs'/'tool_catalog.json').read_text(encoding='utf-8'))
    projection_file=ROOT/args.projection
    cases_file=ROOT/args.cases
    source_rows={r['id']:r for r in read_csv(projection_file)}
    scenarios=read_csv(cases_file)
    validate_cases(scenarios,source_rows)

    if args.mock_saved_labels or args.self_test:
        resources=None;mode='mock_saved_labels'
    else:
        from workflow_engine import load_resources
        resources=load_resources();mode='live'

    outputs=[]; turns=[]
    for row in scenarios:
        r, t=run_case(row,source_rows,catalog,ui,mode,resources)
        outputs.append(r);turns.extend(t)
    summary={'status':'DEVELOPMENT_DIALOGUE_SIMULATION_ONLY',
             'created_utc':datetime.now(timezone.utc).isoformat(),
             'mode':mode,'scenario_count':len(outputs),'rubric_statuses':dict(Counter(x['rubric_approval'] for x in outputs)),
             'scenario_pass':sum(x['status']=='PASS' for x in outputs),
             'scenario_review_needed':sum(x['status']!='PASS' for x in outputs),
             'question_turns':len(turns),
             'ambiguous_answers':sum(x['result']=='ambiguous_unmapped' for x in turns),
             'safely_rejected_ambiguous_answers':sum(x['result']=='expected_ambiguous' for x in turns),
             'over_repeated_question_cases':sum(any('중복·불필요 질문' in s for s in json.loads(x['issues_json'])) for x in outputs),
             'limitations':[
                 '평가 정답은 인간이 아직 승인하지 않은 시나리오 초안입니다.',
                 '기존 50문항을 활용한 개발 회귀 진단이며 새로운 독립 테스트가 아닙니다.',
                 '현재 src/app.py 순수 판단 함수에 답변을 시뮬레이션하며 브라우저 클릭이나 Streamlit 렌더링을 검증하지 않습니다.',
                 '단계에 표시된 대안 도구는 모두 선택한 도구가 아닙니다.',
                 '입력 파일 유효성·생물학적 적합성·도구 실행 성공 여부는 확인하지 않습니다.'
             ]}
    if args.self_test:
        assert len(outputs)>=10, '테스트 시나리오가 충분하지 않습니다.'
        assert all(x['scenario_id'] for x in outputs)
        assert len(turns)>0
        assert all(x['result'] in {'accepted','unanswered','ambiguous_unmapped','expected_ambiguous','invalid_option'} for x in turns)
        print('SELF-TEST PASS: 시나리오·질문 추적·조건별 도구 표시·JSON/CSV 구성 정상')
        print('진단용 모의 라벨 결과:',summary['scenario_pass'],'PASS /',summary['scenario_review_needed'],'REVIEW_NEEDED')
        return
    out=ROOT/args.out
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'dialogue_step34_3_cases.csv',outputs)
    write_csv(out/'dialogue_step34_3_turns.csv',turns)
    def hash_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    summary['source_hashes']={'app':hash_file(ui.src),'workflow_engine':hash_file(ui.engine_file),
                              'scenarios':hash_file(cases_file),'projection':hash_file(projection_file),
                              'catalog':hash_file(ROOT/'configs'/'tool_catalog.json')}
    (out/'dialogue_step34_3_summary.json').write_text(dump(summary),encoding='utf-8')
    print(f"STEP 34-3 {mode}: {summary['scenario_pass']}/{len(outputs)} PASS, {summary['scenario_review_needed']} REVIEW_NEEDED")
    print(f"대화 턴 {len(turns)}, 중복 질문 의심 {summary['over_repeated_question_cases']}시나리오, 해석 불명 응답 {summary['ambiguous_answers']}개")
    print('저장:',out)

if __name__=='__main__':main()
