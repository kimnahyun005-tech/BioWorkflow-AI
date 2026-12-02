#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STEP 39 — frozen one-time *candidate* holdout (60 prompts + 16 natural-text dialogues).

Gold is an AI-authored DRAFT until a person has independently checked and
approved each row. Run only from the project root. This module does NOT change
BioWorkflow AI's model, rules, catalog or existing STEP35 results.

IMPORTANT: Unlike the original STEP35, the initial dialogue answers must be
natural-language {"text": "..."} objects. Raw option codes do not count.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,platform,sys,unicodedata,re
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
if str(SRC) not in sys.path: sys.path.insert(0,str(SRC))
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))  # joblib unpickling: src.*

TYPES=('SPECIFIC_TASK','BROAD_GOAL','NEEDS_CLARIFICATION','OUT_OF_SCOPE')
INTENTS=('DEG','COEXPRESSION','DISEASE_GENE','COMPOUND_TARGET','PPI','ENRICHMENT','DOCKING','MD','STRUCTURE_VIS')
GOLD_PATH=Path('data/step39_holdout_60.csv')
DIALOGUE_PATH=Path('data/step39_dialogue_16.csv')
OUT=Path('results/step39_holdout')
# Freeze every source that can change predictions, UI decisions or evaluation.
SOURCE_PATHS=(
'src/app.py','src/workflow_engine.py','src/intent_rules.py','src/scope_guard.py',
'src/intent_refinement_step33_2.py','src/step36_semantic_cues.py',
'src/step37_request_type.py','src/step38_context_hints.py',
'src/step35_projector.py','src/step35_gold_validation.py',
'src/evaluate_step35_holdout.py','src/evaluate_step39_holdout.py',
'configs/tool_catalog.json',
)
MODEL_FILES=(
'models/model_A_type_fixed.joblib','models/model_A_intent_fixed.joblib','models/model_A_labels.joblib',
'models/model_B_type.joblib','models/model_B_intent.joblib','models/model_B_labels.joblib',
'models/model_C_type.joblib','models/model_C_intent.joblib','models/model_C_labels.joblib',
)

def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):return sha(Path(p).read_bytes())
def read(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def j(r,k,default=None):
    val=r.get(k,'').strip()
    if not val:return [] if default is None else default
    try:return json.loads(val)
    except json.JSONDecodeError as ex:raise ValueError(f'{r.get("id") or r.get("scenario_id")}: {k} JSON: {ex}') from ex

def req(cond,msg):
    if not cond:raise ValueError(msg)

def validate(gold,scenarios, require_approved=False):
    from step35_gold_validation import validate_gold_semantics
    req(len(gold)==60,f'Gold 문항이 60개가 아님: {len(gold)}')
    req([r['id'] for r in gold]==[f'N{i:03d}' for i in range(1,61)],'N001~N060 순서/ID 중복')
    req(len({r['text'] for r in gold})==60,'중복 원문')
    tool_ids=set(json.loads((ROOT/'configs/tool_catalog.json').read_text(encoding='utf8'))['tools'])
    for r in gold:
        rid=r['id'];t=r['request_type'];labs=r['intent_labels'].split('|') if r['intent_labels'] else []
        req(t in TYPES,f'{rid}: 잘못된 요청 유형')
        req(len(labs)==len(set(labs)) and set(labs).issubset(INTENTS),f'{rid}: 분석 목적 오류')
        req((t=='SPECIFIC_TASK')==bool(labs),f'{rid}: 구체적 요청/라벨 불일치')
        for field in ('required_tool_groups_json','required_edges_json','required_tool_edges_json',
                      'parallel_group_json','forbidden_edges_json','forbidden_tool_ids_json'):
            req(isinstance(j(r,field),list),f'{rid}: {field} 배열이어야 함')
        groups=j(r,'required_tool_groups_json')
        if t=='SPECIFIC_TASK':req(bool(groups),f'{rid}: 필수 도구 그룹 없음')
        else:
            req(not any(j(r,k) for k in ('required_tool_groups_json','required_edges_json','required_tool_edges_json',
                'parallel_group_json','forbidden_edges_json','forbidden_tool_ids_json')),
                f'{rid}: 비구체 요청에 도구/엣지 요구')
        flat={id for group in groups for id in group}
        req(flat.issubset(tool_ids) and set(j(r,'forbidden_tool_ids_json')).issubset(tool_ids),
            f'{rid}: 카탈로그에 없는 도구 ID')
        for fld in ('review_status','tool_rubric_status'):
            req(r.get(fld) in ('pending','approved','needs_revision'),f'{rid}: {fld} 상태 잘못됨')
            if require_approved:req(r[fld]=='approved',f'{rid}: {fld} 미승인')
    validate_gold_semantics(gold)  # validates both directions of parallel, tool edges, cycles, forbidden IDs
    req(len(scenarios)==16,'자연어 대화 시나리오 16개가 아님')
    req([c['scenario_id'] for c in scenarios]==[f'F{i:02d}' for i in range(1,17)],'F01~F16 시나리오 순서/ID')
    from step35_projector import load_ui
    valid_questions=load_ui(ROOT).questions  # Only schema; do not run model or natural-text parser
    lookup={r['id']:r for r in gold}
    for s in scenarios:
        sid=s['scenario_id'];rid=s['source_id']
        req(rid in lookup,f'{sid}: 없는 source_id {rid}')
        r=lookup[rid]
        req(s['source_text_sha256']==sha(r['text'].encode('utf8')),f'{sid}: 다른 질문을 참조하는 source_id')
        req(s['source_intents']==r['intent_labels'],f'{sid}: 분석 목적이 참조 질문과 다름')
        req(s['expected_type']==r['request_type'],f'{sid}: 요청 유형 불일치')
        for field in ('required_active_groups_json','required_edges_json','required_tool_edges_json',
                      'forbidden_edges_json','forbidden_visible_tools_json','forbidden_questions_json'):
            req(isinstance(j(s,field),list),f'{sid}: {field} 배열 아님')
        for fld,srcfld in (('required_edges_json','required_edges_json'),
                           ('required_tool_edges_json','required_tool_edges_json'),
                           ('forbidden_edges_json','forbidden_edges_json')):
            req({tuple(q) for q in j(s,fld)}.issubset({tuple(q) for q in j(r,srcfld)}),
                f'{sid}: 원본에 없는 {fld} 요구')
        permitted={a for group in j(r,'required_tool_groups_json') for a in group}
        for group in j(s,'required_active_groups_json'):
            req(bool(group) and set(group).intersection(permitted),f'{sid}: 원본 Gold와 호환되지 않는 도구 그룹')
        req(set(j(s,'forbidden_visible_tools_json')).issubset(set(j(r,'forbidden_tool_ids_json'))),
            f'{sid}: 원본에 없는 금지 도구')
        ans=j(s,'answers_json',{});expect=j(s,'expected_parsed_json',{});inferred=j(s,'expected_inferred_json',{})
        req(isinstance(ans,dict) and isinstance(expect,dict) and isinstance(inferred,dict),f'{sid}: 답변 JSON 객체 아님')
        req(set(ans)==set(expect),f'{sid}: 자유형 답변에 대응하는 기대 해석 누락/추가')
        for k,v in ans.items():
            req(k in valid_questions,f'{sid}: 존재하지 않는 질문 키 {k}')
            req(expect[k] in valid_questions[k]['options'],f'{sid}: {k} 잘못된 기대 해석 코드')
            req(isinstance(v,dict) and set(v)=={'text'} and isinstance(v['text'],str) and v['text'].strip(),
                f'{sid}: {k}는 자연어 {{"text":"..."}}만 허용; 선택지 코드 금지')
            req(isinstance(expect[k],str) and expect[k],f'{sid}: {k} 기대 해석 코드 누락')
        req(s.get('rubric_approval') in ('pending','approved','needs_revision'),f'{sid}: 검토 상태 오류')
        if require_approved:req(s['rubric_approval']=='approved',f'{sid}: 미승인')
    return Counter(r['request_type'] for r in gold)

def frozen_sources():
    paths=list(SOURCE_PATHS)+list(MODEL_FILES)
    if (ROOT/'src/tokenizer_utils.py').is_file():paths.append('src/tokenizer_utils.py')
    absent=[p for p in paths if not (ROOT/p).is_file()]
    if absent:raise FileNotFoundError('평가 동결에 필요한 프로젝트 파일 누락:\n'+'\n'.join(absent))
    return {p:filehash(ROOT/p) for p in sorted(set(paths))}

def canonical(gold,scenarios):
    return sha(enc([gold,scenarios]).encode('utf8'))

def guard_output_dir(out):
    if out.exists() and any(p.is_file() and p.name!='frozen_manifest.json' for p in out.iterdir()):
        raise SystemExit('STEP39 결과 파일이 이미 존재하여 재평가/덮어쓰기를 중단합니다: '+str(out))

def freeze(gold,scenarios,out):
    validate(gold,scenarios,True)
    guard_output_dir(out)
    manifest=out/'frozen_manifest.json'
    if manifest.exists():raise SystemExit('STEP39 동결 기록이 이미 있습니다. 수정이 필요하다면 최초 평가 이전인지 확인하고 수동으로 백업해야 합니다.')
    hashes=frozen_sources()
    out.mkdir(parents=True,exist_ok=True)
    data={'status':'STEP39_FROZEN_BEFORE_FIRST_EVALUATION','created_utc':datetime.now(timezone.utc).isoformat(),
          'gold_cases':len(gold),'natural_dialogue_cases':len(scenarios),'gold_and_dialogue_hash':canonical(gold,scenarios),
          'gold_file_sha256':filehash(GOLD_PATH),'dialogue_file_sha256':filehash(DIALOGUE_PATH),
          'source_sha256':hashes,'python_version':platform.python_version(),
          'warning':'독립 평가를 한 번 실행한 후에는 같은 데이터로 개선 버전의 독립 점수를 다시 계산하지 않습니다.'}
    manifest.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    print('FREEZE PASS — 승인된 60문항·자유형 대화 16개·프로젝트 코드/모델 동결')

def frozen_check(gold,scenarios,out):
    p=out/'frozen_manifest.json'
    if not p.is_file():raise SystemExit('평가 전 Gold 승인 및 --freeze 필수')
    manifest=json.loads(p.read_text(encoding='utf8'))
    req(manifest['gold_and_dialogue_hash']==canonical(gold,scenarios),'동결 이후 정답/대화 변경 감지')
    req(manifest['gold_file_sha256']==filehash(GOLD_PATH),'동결 이후 Gold 파일 변경 감지')
    req(manifest['dialogue_file_sha256']==filehash(DIALOGUE_PATH),'동결 이후 대화 파일 변경 감지')
    current=frozen_sources()
    modified=[p for p in set(current)|set(manifest['source_sha256']) if current.get(p)!=manifest['source_sha256'].get(p)]
    req(not modified,'동결 이후 모델/소스 변경 감지: '+', '.join(sorted(modified)))
    return manifest

def writecsv(dest,rows):
    if not rows:return
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def score_dialogues(scenarios,gold,outputs,catalog):
    from step35_projector import load_ui,reset_seed,project,maximum_group_matching
    from step35_gold_validation import active_tool_edge_score,conflicting_intent_edges
    ui=load_ui(ROOT);lookup={r['id']:i for i,r in enumerate(gold)}
    cases=[];turns=[]
    for row in scenarios:
        sid=row['scenario_id'];rid=row['source_id'];i=lookup[rid]
        pred=outputs['C_full_pipeline'][i]
        ordered=reset_seed(ui,gold[i]['text'],pred,catalog)
        inferred=dict(ui.session.bio_answers)
        answers=dict(inferred)
        plan=j(row,'answers_json',{});expected=j(row,'expected_parsed_json',{});asked=[];issues=[]
        for turn in range(1,25):
            q=ui.app['next_question'](ordered,answers) if ordered else None
            if q is None:break
            if q in asked:
                issues.append('동일 질문 반복: '+q);break
            asked.append(q)
            if q not in plan:
                turns.append({'scenario_id':sid,'turn':turn,'question_key':q,'answer_text':'','expected_code':'','parsed_code':'','outcome':'NO_PREPARED_ANSWER'})
                issues.append('시나리오에 답변 없음: '+q);break
            response=plan[q]['text']
            parsed=ui.app['interpret_answer'](q,response)
            outcome='ACCEPTED' if parsed is not None else 'UNCLEAR'
            turns.append({'scenario_id':sid,'turn':turn,'question_key':q,'answer_text':response,
                          'expected_code':expected[q],'parsed_code':parsed or '', 'outcome':outcome})
            if parsed!=expected[q]:
                issues.append(f'자연어 해석 오류 {q}: 기대={expected[q]}, 실제={parsed}');break
            if parsed not in ui.questions[q]['options']:
                issues.append(f'{q}: 지원하지 않는 답변 코드 {parsed}');break
            answers[q]=parsed
        if len(asked)>=24:issues.append('질문 최대 턴 초과')
        for key,value in j(row,'expected_inferred_json',{}).items():
            if inferred.get(key)!=value:issues.append(f'초기 조건 반영 오류 {key}')
        for key in j(row,'forbidden_questions_json'):
            if key in asked:issues.append('중복/불필요 질문 '+key)
        state=project(ui,ordered,pred,catalog,answers)
        cards=state['cards'];active_cards=[c for c in cards if c['active']]
        expected_groups=j(row,'required_active_groups_json')
        matched=maximum_group_matching(expected_groups,active_cards)
        if matched<len(expected_groups):issues.append(f'필수 활성 도구 {matched}/{len(expected_groups)}')
        forbidden=set(j(row,'forbidden_visible_tools_json'))
        if forbidden&set(state['visible_tool_ids']):issues.append('금지 도구 노출 '+enc(sorted(forbidden&set(state['visible_tool_ids']))))
        wanted={tuple(x) for x in j(row,'required_edges_json')}
        actual={tuple(x) for x in state['edges']}
        if not wanted.issubset(actual):issues.append('필수 분석 연결 누락')
        forbidden_links=conflicting_intent_edges(state['edges'],j(row,'forbidden_edges_json'),j(gold[i],'parallel_group_json'))
        if forbidden_links:issues.append('병렬/금지 연결 위반 '+enc(forbidden_links))
        tool_edges=j(row,'required_tool_edges_json')
        met=active_tool_edge_score(cards,tool_edges,active_only=True)
        if met!=len(tool_edges):issues.append(f'활성 도구 순서 누락 {met}/{len(tool_edges)}')
        if pred.get('request_type')!=row['expected_type']:issues.append('요청 유형 불일치')
        cases.append({'scenario_id':sid,'source_id':rid,'expected_type':row['expected_type'],
            'actual_type':pred.get('request_type'),'initial_inferred_json':enc(inferred),
            'questions_asked_json':enc(asked),'final_answers_json':enc(answers),
            'visible_tool_ids_json':enc(state['visible_tool_ids']),
            'active_tool_candidate_ids_json':enc(state['active_tool_candidate_ids']),
            'unambiguous_active_tool_ids_json':enc(state['unambiguous_active_tool_ids']),
            'unresolved_active_OR_groups_json':enc(state['unresolved_active_alternative_groups']),
            'active_tool_groups_json':enc(state['active_tool_groups']),
            'cards_json':enc(cards),'edges_json':enc(state['edges']),
            'required_groups':len(expected_groups),'active_matched_groups':matched,
            'issue_count':len(issues),'issues_json':enc(issues),'status':'PASS' if not issues else 'REVIEW_NEEDED',
            'manual_quality_review':'','manual_notes':''})
    return cases,turns

def evaluate(gold,scenarios,out):
    from evaluate_step35_holdout import predict_all,calc_metrics,project_all
    from step35_projector import load_ui,reset_seed,project
    manifest=frozen_check(gold,scenarios,out)
    guard_output_dir(out)
    catalog,outputs=predict_all(gold)
    metrics=calc_metrics(gold,outputs)
    workflow_rows,workflow_summary=project_all(gold,outputs,catalog)
    dialogue_rows,turn_rows=score_dialogues(scenarios,gold,outputs,catalog)
    class_rows=[]
    for i,r in enumerate(gold):
        x={'id':r['id'],'text':r['text'],'gold_type':r['request_type'],'gold_intents':r['intent_labels']}
        for name,preds in outputs.items():
            p=preds[i];x[f'{name}_type']=p.get('request_type','');x[f'{name}_intents']='|'.join(p.get('intent_labels',[]))
        class_rows.append(x)
    # Only after full completion do we publish files (avoid marking failed imports as an evaluation).
    out.mkdir(parents=True,exist_ok=True)
    writecsv(out/'step39_classification_60.csv',class_rows)
    writecsv(out/'step39_workflow_60.csv',workflow_rows)
    writecsv(out/'step39_dialogue_16.csv',dialogue_rows)
    writecsv(out/'step39_dialogue_turns.csv',turn_rows)
    holdout_or_ids=[]
    for w in workflow_rows:
        cards=json.loads(w['visible_cards_json'])
        if any(card.get('active') and len(card['tool_options'])>1 for card in cards):holdout_or_ids.append(w['id'])
    dialogue_or_ids=[d['scenario_id'] for d in dialogue_rows if json.loads(d['unresolved_active_OR_groups_json'])]
    summary={'status':'STEP39_FIRST_HOLDOUT_EVALUATION','created_utc':datetime.now(timezone.utc).isoformat(),
       'gold_count':len(gold),'specific_count':sum(r['request_type']=='SPECIFIC_TASK' for r in gold),
       'dialogue_count':len(scenarios),'frozen_at':manifest['created_utc'],
       'holdout_unresolved_active_OR_case_ids':holdout_or_ids,'dialogue_unresolved_active_OR_scenario_ids':dialogue_or_ids,
       'model_scores':metrics,'workflow_initial':workflow_summary,
       'dialogue_pass':sum(x['status']=='PASS' for x in dialogue_rows),
       'dialogue_review_needed':sum(x['status']!='PASS' for x in dialogue_rows),
       'question_turns':len(turn_rows),
       'dialogue_natural_text_parsed':sum(t['outcome']=='ACCEPTED' for t in turn_rows),
       'dialogue_scenarios_with_natural_text_turn':len({t['scenario_id'] for t in turn_rows if t['answer_text']}),
       'dialogue_scenarios_without_turn':len(scenarios)-len({t['scenario_id'] for t in turn_rows}),
       'dialogue_natural_text_unclear':sum(t['outcome']=='UNCLEAR' for t in turn_rows),
       'dialogue_natural_text_missing_plan':sum(t['outcome']=='NO_PREPARED_ANSWER' for t in turn_rows),
       'limitations':['AI 작성 및 인간 승인 후보 문장: 실제 사용자 데이터 대표성을 보장하지 않음',
           '후속 대화는 사전 작성된 자연어 응답 시뮬레이션이지 브라우저 사용성 실험이 아님',
           '도구 표시/활성 상태는 도구 실행 성공률이나 생물학적 적합성의 증거가 아님',
           '첫 평가 후 같은 문장으로 규칙을 수정해 재평가한 수치는 독립 성능이 아님']}
    (out/'step39_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print('STEP39 FIRST EVALUATION COMPLETED | C request accuracy',
        f"{metrics['C_full_pipeline']['type_accuracy']:.3f}",
        '| C intent macro F1',f"{metrics['C_full_pipeline']['intent_macro_f1']:.3f}")
    print('required group visible / active:',workflow_summary['required_groups_visible'],
        '/',workflow_summary['required_groups_active'],'/',workflow_summary['required_groups'])
    print('natural dialogues PASS:',summary['dialogue_pass'],'/',len(scenarios))

def self_test():
    from step35_gold_validation import active_tool_edge_score,conflicting_intent_edges
    rows=read(GOLD_PATH);cases=read(DIALOGUE_PATH)
    validate(rows,cases)
    assert sum(r['request_type']=='SPECIFIC_TASK' for r in rows)==42
    assert active_tool_edge_score([{'tool_options':['openmm'],'active':False},
      {'tool_options':['mdanalysis'],'active':True}],[['openmm','mdanalysis']])==0
    assert conflicting_intent_edges([['COEXPRESSION','DEG']],
        [['DEG','COEXPRESSION'],['COEXPRESSION','DEG']])==[['COEXPRESSION','DEG']]
    bad=[dict(c) for c in cases]
    bad[3]['source_id']='N020'
    try:validate(rows,bad)
    except ValueError:pass
    else:raise AssertionError('잘못된 source_id 검증 실패')
    bad_gold=[dict(r) for r in rows];bad_gold[33]['required_tool_edges_json']='[["openmm","mdanalysis"]]'
    try:validate(bad_gold,cases)
    except ValueError:pass
    else:raise AssertionError('원문에 없는 도구 순서 검증 실패')
    bad_dialogue=[dict(c) for c in cases];bad_dialogue[0]['answers_json']='{"expression":"counts"}'
    try:validate(rows,bad_dialogue)
    except ValueError:pass
    else:raise AssertionError('선택지 코드가 자유형 대화로 통과')
    print('SELF-TEST PASS: 60 Gold / 16 dialogues, wrong-ID & wrong-tool-edge blocked, natural text required')

def main():
    p=argparse.ArgumentParser(description='STEP39 once-only new holdout; human approval mandatory')
    a=p.add_mutually_exclusive_group(required=True)
    for name in ('self-test','validate','freeze','evaluate'):a.add_argument('--'+name,action='store_true')
    args=p.parse_args()
    if args.self_test:self_test();return
    gold=read(GOLD_PATH);cases=read(DIALOGUE_PATH)
    count=validate(gold,cases,require_approved=False)
    if args.validate:
        print('VALIDATION PASS (draft allowed): types',dict(count),
            '| gold approvals',dict(Counter(r['review_status'] for r in gold)),
            '| tool approvals',dict(Counter(r['tool_rubric_status'] for r in gold)),
            '| dialogue approvals',dict(Counter(c['rubric_approval'] for c in cases)))
        return
    if args.freeze:freeze(gold,cases,OUT);return
    validate(gold,cases,require_approved=True)
    evaluate(gold,cases,OUT)

if __name__=='__main__': main()
