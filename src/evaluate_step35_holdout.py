#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STEP 35: one-time frozen holdout (64 new questions; 12 dialogue scenarios).

From project root:
    python src/evaluate_step35_holdout.py --self-test
    python src/evaluate_step35_holdout.py --freeze
    # Review labels/required tools independently, mark both statuses approved in XLSX.
    python src/evaluate_step35_holdout.py --evaluate

This is *not* a substitute for human-reviewed gold or end-to-end biological tool execution.
Never use these holdout predictions to tune the same evaluation dataset.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, platform, shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from step35_gold_validation import (validate_gold_semantics, validate_dialogue_bindings, active_tool_edge_score, conflicting_intent_edges)

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
if str(SRC) not in sys.path:sys.path.insert(0,str(SRC))

TYPES=['SPECIFIC_TASK','BROAD_GOAL','NEEDS_CLARIFICATION','OUT_OF_SCOPE']
LABELS=['DEG','COEXPRESSION','DISEASE_GENE','COMPOUND_TARGET','PPI','ENRICHMENT','DOCKING','MD','STRUCTURE_VIS']
MODEL_FILES={
    'A':('model_A_type_fixed.joblib','model_A_intent_fixed.joblib','model_A_labels.joblib'),
    'B':('model_B_type.joblib','model_B_intent.joblib','model_B_labels.joblib'),
    'C':('model_C_type.joblib','model_C_intent.joblib','model_C_labels.joblib'),
}
FROZEN_SOURCE=['src/app.py','src/workflow_engine.py','src/intent_rules.py',
    'src/scope_guard.py','src/intent_refinement_step33_2.py',
    'src/evaluate_step35_holdout.py','src/step35_projector.py','src/step35_gold_validation.py','src/export_step35_gold.py',
    'configs/tool_catalog.json']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def jdump(value):return json.dumps(value,ensure_ascii=False,sort_keys=True)
def read_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save_csv(path, rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def read_gold(path):
    if path.suffix.lower()=='.csv':return read_csv(path)
    if path.suffix.lower() in ('.xlsx','.xls'):
        try:import pandas as pd
        except ImportError as e:raise SystemExit('엑셀을 읽으려면 pandas/openpyxl이 필요합니다: pip install pandas openpyxl') from e
        return pd.read_excel(path,sheet_name='holdout_64',dtype=str).fillna('').to_dict(orient='records')
    raise SystemExit('골드 파일은 .xlsx 또는 UTF-8 .csv이어야 합니다.')

def parse_j(row,field,default=None):
    raw=str(row.get(field,'')).strip()
    if not raw:return default if default is not None else []
    try:value=json.loads(raw)
    except (ValueError,TypeError) as e:raise ValueError(f"{row.get('id') or row.get('scenario_id')}: {field} JSON 오류: {e}") from e
    return value

def validate_gold(rows,approved=False):
    if len(rows)!=64:raise ValueError(f'총 64개 문항이어야 하는데 {len(rows)}개입니다')
    if [r['id'] for r in rows]!=[f'H{i:03d}' for i in range(1,65)]:raise ValueError('H001~H064 ID 순서/중복 오류')
    if len({r['text'] for r in rows})!=64:raise ValueError('동일 문장 중복')
    for r in rows:
        k=r['id'];t=r['request_type'];labs=[v.strip() for v in r['intent_labels'].split('|') if v.strip()]
        if t not in TYPES:raise ValueError(f'{k}: 잘못된 요청유형 {t}')
        if len(labs)!=len(set(labs)) or any(l not in LABELS for l in labs):raise ValueError(f'{k}: 잘못된 분석목적 {labs}')
        if (t=='SPECIFIC_TASK')!=bool(labs):raise ValueError(f'{k}: SPECIFIC_TASK/분석 목적 불일치')
        groups=parse_j(r,'required_tool_groups_json');edges=parse_j(r,'required_edges_json');forbidden=parse_j(r,'forbidden_tool_ids_json')
        tool_edges=parse_j(r,'required_tool_edges_json');bad_edges=parse_j(r,'forbidden_edges_json');parallel=parse_j(r,'parallel_group_json')
        if not all(isinstance(x,list) for x in (groups,edges,forbidden,tool_edges,bad_edges,parallel)):raise ValueError(f'{k}: JSON 컬럼 배열 필요')
        if t=='SPECIFIC_TASK' and not groups:raise ValueError(f'{k}: 필수 도구 그룹이 비어 있습니다')
        if t!='SPECIFIC_TASK' and (groups or edges or forbidden or tool_edges or bad_edges or parallel):raise ValueError(f'{k}: 비구체적 요청에 도구 골드가 있습니다')
        if any(not isinstance(x,list) or not x or not all(isinstance(a,str) for a in x) for x in groups):raise ValueError(f'{k}: 도구 그룹은 비어있지 않은 OR 배열')
        if any(not isinstance(x,list) or len(x)!=2 for x in edges+tool_edges+bad_edges):raise ValueError(f'{k}: 순서 엣지는 [앞,뒤] 쌍')
        if any(not isinstance(x,list) or len(x)!=2 for x in parallel):raise ValueError(f'{k}: 병렬 그룹은 2개 라벨 쌍')
        for fld in ['review_status','tool_rubric_status']:
            if r.get(fld) not in ('approved','pending','needs_revision'):
                raise ValueError(f'{k}: {fld}는 approved/pending/needs_revision')
            if approved and r[fld]!='approved':raise ValueError(f'{k}: {fld}가 {r[fld]}입니다. 골드 확인 후 승인하십시오')
    validate_gold_semantics(rows)
    return Counter(r['request_type'] for r in rows)

def text_fingerprint(rows):
    payload=[[r['id'],r['text']] for r in rows]
    return hashlib.sha256(jdump(payload).encode('utf-8')).hexdigest()

def source_hashes(root):
    paths=list(FROZEN_SOURCE)
    if (root/'src/tokenizer_utils.py').exists():paths.append('src/tokenizer_utils.py')
    for triple in MODEL_FILES.values():paths += [f'models/{filename}' for filename in triple]
    absent=[p for p in paths if not (root/p).is_file()]
    if absent:raise FileNotFoundError('동결에 필요한 프로젝트 파일이 없습니다:\n'+'\n'.join(absent))
    return {p:sha(root/p) for p in sorted(set(paths))}

def rubric_fingerprint(rows):
    """Freeze every gold label, review status, and dialogue case field after approval."""
    return hashlib.sha256(jdump(rows).encode('utf-8')).hexdigest()


def has_evaluation_outputs(outdir):
    return any((outdir/x).exists() for x in (
        'step35_summary.json','step35_classification_64.csv',
        'step35_workflow_64.csv','step35_dialogue_12.csv',
        'step35_dialogue_turns.csv'))


def freeze(rows,cases,manifest,rebaseline=False):
    validate_gold(rows,approved=True)
    validate_dialogue_bindings(cases,rows,require_approved=True)
    if has_evaluation_outputs(manifest.parent):
        raise SystemExit('이미 STEP35 평가 산출물이 있으므로 재동결/덮어쓰기를 금지합니다.')
    previous=None
    if manifest.exists():
        if not rebaseline:
            raise SystemExit('이미 동결된 기록이 있습니다. 수정 전 동결이면 승인 후 --refreeze-before-evaluation을 명시하세요: '+str(manifest))
        previous=manifest.read_bytes()
        backup=manifest.with_name('frozen_manifest_pre_fix_'+sha(manifest)[:12]+'.json')
        if backup.exists():raise SystemExit('기존 동결 기록 보관 파일이 이미 있으므로 자동 덮어쓰지 않습니다: '+str(backup))
        backup.write_bytes(previous)
    hashes=source_hashes(ROOT)
    m={'status':'FROZEN_BEFORE_FIRST_EVALUATION','created_utc':datetime.now(timezone.utc).isoformat(),
       'case_count':len(rows),'text_ids_sha256':text_fingerprint(rows),
       'gold_rubric_sha256':rubric_fingerprint(rows),'dialogue_rubric_sha256':rubric_fingerprint(cases),
       'source_sha256':hashes,'gold_review_state':dict(Counter(r['review_status'] for r in rows)),
       'tool_review_state':dict(Counter(r['tool_rubric_status'] for r in rows)),
       'dialogue_review_state':dict(Counter(c['rubric_approval'] for c in cases)),
       'python_version':platform.python_version(),
       'previous_manifest_sha256':hashlib.sha256(previous).hexdigest() if previous else None,
       'notice':'골드와 모델·코드를 승인 뒤 동결했습니다. 한 번 평가한 후에는 같은 문항으로 새 독립 평가를 하지 마세요.'}
    manifest.parent.mkdir(parents=True,exist_ok=True)
    manifest.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FREEZE PASS: 승인된 64문항·12대화·모델/규칙/카탈로그 동결')
    print('기록 파일:',manifest)


def check_freeze(rows,cases,manifest):
    if not manifest.is_file():raise SystemExit('먼저 승인 후 --freeze를 실행하십시오.')
    m=json.loads(manifest.read_text(encoding='utf-8'))
    if 'gold_rubric_sha256' not in m or 'dialogue_rubric_sha256' not in m:
        raise SystemExit('이 동결 기록은 수정 전 구형 형식입니다. 첫 평가 이전인 경우 --refreeze-before-evaluation을 실행하십시오.')
    if m['text_ids_sha256']!=text_fingerprint(rows):raise SystemExit('동결 이후 문장/ID 변경 감지. 평가 중단')
    if m['gold_rubric_sha256']!=rubric_fingerprint(rows):raise SystemExit('동결 이후 Gold 정답/승인 변경 감지. 평가 중단')
    if m['dialogue_rubric_sha256']!=rubric_fingerprint(cases):raise SystemExit('동결 이후 대화 시나리오 정답/승인 변경 감지. 평가 중단')
    now=source_hashes(ROOT)
    differences=[p for p in set(now)|set(m['source_sha256']) if now.get(p)!=m['source_sha256'].get(p)]
    if differences:raise SystemExit('동결 이후 코드/모델/카탈로그 수정 감지. 평가 중단:\n'+'\n'.join(sorted(differences)))
    return m

def calc_metrics(rows,outputs):
    import numpy as np
    from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score
    gold_type=[r['request_type'] for r in rows]
    specific=[i for i,r in enumerate(rows) if r['request_type']=='SPECIFIC_TASK']
    y_true=np.array([[int(label in rows[i]['intent_labels'].split('|')) for label in LABELS] for i in specific],dtype=int)
    results={}
    for k,preds in outputs.items():
        y_type=[p.get('request_type','') for p in preds]
        y_pred=np.array([[int(label in preds[i].get('intent_labels',[])) for label in LABELS] for i in specific],dtype=int)
        results[k]={
            'type_n':len(rows),'type_accuracy':float(accuracy_score(gold_type,y_type)),
            'type_macro_f1':float(f1_score(gold_type,y_type,labels=TYPES,average='macro',zero_division=0)),
            'type_correct':sum(a==b for a,b in zip(gold_type,y_type)),
            'intent_n_gold_specific':len(specific),
            'intent_micro_precision':float(precision_score(y_true,y_pred,average='micro',zero_division=0)),
            'intent_micro_recall':float(recall_score(y_true,y_pred,average='micro',zero_division=0)),
            'intent_micro_f1':float(f1_score(y_true,y_pred,average='micro',zero_division=0)),
            'intent_macro_f1':float(f1_score(y_true,y_pred,average='macro',zero_division=0)),
            'intent_exact_match':float((y_true==y_pred).all(axis=1).mean()),
            'intent_exact_correct':int((y_true==y_pred).all(axis=1).sum()),
            'per_label_f1':{lab:float(f1_score(y_true[:,j],y_pred[:,j],zero_division=0)) for j,lab in enumerate(LABELS)}
        }
    return results

def predict_all(rows):
    import joblib
    from workflow_engine import load_resources,predict_request
    from intent_rules import refine_intents
    from scope_guard import apply_scope_guard
    from intent_refinement_step33_2 import refine_workflow_intents
    resources=load_resources();catalog=resources[0]
    models={name:tuple(joblib.load(ROOT/'models'/x) for x in files) for name,files in MODEL_FILES.items()}
    outputs={k:[] for k in ['A','B','C','C_full_pipeline']}
    for r in rows:
        raw_c=None
        for name,items in models.items():
            raw=predict_request(r['text'],*items)
            outputs[name].append(raw)
            if name=='C':raw_c=raw
        final=refine_workflow_intents(r['text'],apply_scope_guard(r['text'],refine_intents(r['text'],raw_c)))
        outputs['C_full_pipeline'].append(final)
    return catalog,outputs

def project_all(rows,outputs,catalog):
    from step35_projector import load_ui,reset_seed,project,maximum_group_matching
    ui=load_ui(ROOT)
    projections=[]
    for r,p in zip(rows,outputs['C_full_pipeline']):
        ordered=reset_seed(ui,r['text'],p,catalog)
        state=project(ui,ordered,p,catalog,ui.session.bio_answers)
        cards=state['cards'];actives=[x for x in cards if x['active']]
        groups=parse_j(r,'required_tool_groups_json')
        forbidden=set(parse_j(r,'forbidden_tool_ids_json'))
        vis=set(state['visible_tool_ids'])
        expected_edges={tuple(v) for v in parse_j(r,'required_edges_json')}
        actual_edges={tuple(v) for v in state['edges']}
        bad_edges={tuple(v) for v in parse_j(r,'forbidden_edges_json')}
        parallel=[tuple(v) for v in parse_j(r,'parallel_group_json')]
        actual_bad_edges=actual_edges & bad_edges
        parallel_violations=[pair for a,b in parallel for pair in ((a,b),(b,a)) if pair in actual_edges]
        required_tool_edges=[tuple(v) for v in parse_j(r,'required_tool_edges_json')]
        tool_edges_met=active_tool_edge_score(cards,required_tool_edges,active_only=True)
        tool_edges_visible_met=active_tool_edge_score(cards,required_tool_edges,active_only=False)
        projections.append({'id':r['id'],'gold_type':r['request_type'],'pred_type':p['request_type'],
          'gold_intents':r['intent_labels'],'pred_intents':'|'.join(p['intent_labels']),
          'inferred_answers_json':jdump(state['answers']), 'next_question_key':state['next_question_key'] or '',
          'visible_cards_json':jdump(cards),'visible_tools_json':jdump(sorted(vis)),
          'edges_json':jdump(state['edges']),'preparations_json':jdump(state['preparations']),
          'required_groups':len(groups),'required_groups_visible':maximum_group_matching(groups,cards),
          'required_groups_active':maximum_group_matching(groups,actives),
          'required_edges':len(expected_edges),'required_edges_met':len(expected_edges&actual_edges),
          'required_tool_edges':len(required_tool_edges),'required_tool_edges_met':tool_edges_met,
          'required_tool_edges_visible_met':tool_edges_visible_met,
          'forbidden_edges_present_json':jdump(sorted([list(x) for x in actual_bad_edges])),
          'parallel_violations_json':jdump([list(x) for x in parallel_violations]),
          'forbidden_visible_tools_json':jdump(sorted(vis&forbidden)),
          'manual_tool_appropriateness':'','manual_question_quality':'','manual_input_suitability':'','manual_notes':''})
    totals={'required_groups':sum(int(r['required_groups']) for r in projections),
            'required_groups_visible':sum(int(r['required_groups_visible']) for r in projections),
            'required_groups_active':sum(int(r['required_groups_active']) for r in projections),
            'required_edges':sum(int(r['required_edges']) for r in projections),
            'required_edges_met':sum(int(r['required_edges_met']) for r in projections),
            'required_tool_edges':sum(int(r['required_tool_edges']) for r in projections),
            'required_tool_edges_met':sum(int(r['required_tool_edges_met']) for r in projections),
            'required_tool_edges_visible_met':sum(int(r['required_tool_edges_visible_met']) for r in projections),
            'forbidden_edge_violation_cases':sum(bool(json.loads(r['forbidden_edges_present_json'])) for r in projections),
            'parallel_violation_cases':sum(bool(json.loads(r['parallel_violations_json'])) for r in projections),
            'forbidden_visible_cases':sum(bool(json.loads(r['forbidden_visible_tools_json'])) for r in projections),
            'interpretation':'도구 순서 충족은 활성화된 카드 기준. 별도 visible 지표는 조건부 대안 포함. 실제 실행 검증 아님.'}
    return projections,totals

def evaluate_dialogue_scenarios(cases,rows,outputs,catalog):
    from step35_projector import load_ui,reset_seed,project,maximum_group_matching
    ui=load_ui(ROOT);lookup={r['id']:i for i,r in enumerate(rows)}
    case_results=[];turns=[]
    for case in cases:
        rid=case['source_id'];sid=case['scenario_id'];issues=[]
        if rid not in lookup:raise ValueError(f'{sid}: 없는 source_id {rid}')
        i=lookup[rid];r=rows[i];p=outputs['C_full_pipeline'][i]
        ordered=reset_seed(ui,r['text'],p,catalog)
        answers=dict(ui.session.bio_answers)
        inferred=dict(answers)
        plan=parse_j(case,'answers_json',{})
        if not isinstance(plan,dict):raise ValueError(f'{sid}: answers_json은 사전')
        asked=[]
        for turn in range(1,25):
            q=ui.app['next_question'](ordered,answers) if ordered else None
            if not q:break
            asked.append(q)
            if q not in plan:
                turns.append({'scenario_id':sid,'turn':turn,'question_key':q,'answer':'','parsed':'','outcome':'UNANSWERED'})
                issues.append('답변 시나리오에 항목 없음: '+q);break
            response=plan[q]
            if isinstance(response,str):parsed=response;mode='selection'
            elif isinstance(response,dict) and list(response)==['text']:
                parsed=ui.app['interpret_answer'](q,response['text']);mode='natural_text'
            else:raise ValueError(f'{sid}:{q} 잘못된 답변 형식')
            if parsed is None:
                turns.append({'scenario_id':sid,'turn':turn,'question_key':q,'answer':jdump(response),'parsed':'','outcome':'UNCLEAR'})
                issues.append('모호한 답변: '+q);break
            if parsed not in ui.questions[q]['options']:
                issues.append(f'{q} 잘못된 코드: {parsed}');break
            answers[q]=parsed
            turns.append({'scenario_id':sid,'turn':turn,'question_key':q,'answer':jdump(response),'parsed':parsed,'outcome':mode})
        for key,value in parse_j(case,'expected_inferred_json',{}).items():
            if inferred.get(key)!=value:issues.append(f'초기 자동반영 실패 {key}: 기대={value}, 실제={inferred.get(key)}')
        for key in parse_j(case,'forbidden_questions_json',[]):
            if key in asked:issues.append('불필요한 질문: '+key)
        final=project(ui,ordered,p,catalog,answers)
        tools=set(final['visible_tool_ids'])
        active=[card for card in final['cards'] if card['active']]
        required=parse_j(case,'required_active_groups_json',[])
        if required and maximum_group_matching(required,active)<len(required):issues.append('최종 활성 도구 그룹 미충족')
        if tools&set(parse_j(case,'forbidden_visible_tools_json',[])):issues.append('금지 도구 화면 노출')
        expect_edges={tuple(e) for e in parse_j(case,'required_edges_json',[])}
        if not expect_edges.issubset({tuple(e) for e in final['edges']}):issues.append('연결 누락')
        blocked=parse_j(case,'forbidden_edges_json',[])
        gold_parallel=parse_j(r,'parallel_group_json',[])
        bad_links=conflicting_intent_edges(final['edges'],blocked,gold_parallel)
        if bad_links:issues.append('금지/병렬 의존성 위반: '+jdump(bad_links))
        required_tool_edges=parse_j(case,'required_tool_edges_json',[])
        tool_edges_met=active_tool_edge_score(final['cards'],required_tool_edges,active_only=True)
        if tool_edges_met<len(required_tool_edges):
            issues.append(f'활성 세부 도구 순서 미충족 {tool_edges_met}/{len(required_tool_edges)}')
        expected_type=case.get('expected_type','')
        if expected_type and p.get('request_type')!=expected_type:issues.append('요청 유형 불일치')
        case_results.append({'scenario_id':sid,'source_id':rid,'expected_type':expected_type,
           'actual_type':p.get('request_type'),'initial_inferred_json':jdump(inferred),
           'questions_json':jdump(asked),'final_answers_json':jdump(answers),
           'final_tools_json':jdump(final['visible_tool_ids']),
           'final_cards_json':jdump(final['cards']),'final_edges_json':jdump(final['edges']),
           'forbidden_edge_violations_json':jdump(bad_links),
           'required_tool_edges_met':tool_edges_met,'required_tool_edges':len(required_tool_edges),
           'issue_count':len(issues),'issues_json':jdump(issues),'status':'PASS' if not issues else 'REVIEW_NEEDED',
           'manual_quality_check':'','manual_notes':''})
    return case_results,turns

def self_test():
    fake=[]
    for i in range(1,65):
        is_spec=i<=46
        fake.append({'id':f'H{i:03d}','text':f'테스트 {i}','request_type':'SPECIFIC_TASK' if is_spec else TYPES[1+(i-47)%3],
            'intent_labels':'DEG' if is_spec else '', 'required_tool_groups_json':'[["limma"]]' if is_spec else '[]',
            'required_edges_json':'[]','forbidden_tool_ids_json':'[]','review_status':'pending','tool_rubric_status':'pending'})
    validate_gold(fake)
    fake_preds={'C_full_pipeline':[{'request_type':r['request_type'],'intent_labels':r['intent_labels'].split('|') if r['intent_labels'] else []} for r in fake]}
    assert calc_metrics(fake,fake_preds)['C_full_pipeline']['type_accuracy']==1
    from step35_projector import maximum_group_matching
    assert maximum_group_matching([['pymol','py3dmol'],['limma']],[{'tool_options':['py3dmol']},{'tool_options':['limma']}])==2
    assert text_fingerprint(fake)!=text_fingerprint(fake[::-1])
    assert active_tool_edge_score([{'tool_options':['openmm'],'active':False},
        {'tool_options':['mdanalysis'],'active':True}],[['openmm','mdanalysis']])==0
    assert active_tool_edge_score([{'tool_options':['openmm'],'active':True},
        {'tool_options':['mdanalysis'],'active':True}],[['openmm','mdanalysis']])==1
    assert conflicting_intent_edges([['COEXPRESSION','DEG']],
            [['DEG','COEXPRESSION'],['COEXPRESSION','DEG']])==[['COEXPRESSION','DEG']]
    actual_gold=read_gold(ROOT/'data/step35_holdout_64.csv')
    actual_cases=read_csv(ROOT/'data/step35_dialogue_12.csv')
    validate_gold(actual_gold)
    validate_dialogue_bindings(actual_cases,actual_gold)
    wrong=[dict(r) for r in actual_gold]
    wrong[33]['required_tool_edges_json']='[["openmm","mdanalysis"]]'
    try:validate_gold(wrong)
    except ValueError:pass
    else:raise AssertionError('H034 잘못된 도구 순서 통과: validator 오류')
    bad_dialogue=[dict(r) for r in actual_cases]
    bad_dialogue[3]['source_id']='H020'
    try:validate_dialogue_bindings(bad_dialogue,actual_gold)
    except ValueError:pass
    else:raise AssertionError('S04 잘못된 참조 ID 통과: validator 오류')
    print('SELF-TEST PASS: Gold 64/대화 12 구조·연결 검증, 잘못된 ID 및 도구 순서 차단, 활성 단계·병렬 제약')

def main():
    p=argparse.ArgumentParser(description='BioWorkflow AI 새 홀드아웃 64문항 단회 평가')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test',action='store_true')
    mode.add_argument('--validate',action='store_true')
    mode.add_argument('--freeze',action='store_true')
    mode.add_argument('--refreeze-before-evaluation',action='store_true')
    mode.add_argument('--evaluate',action='store_true')
    p.add_argument('--gold',type=Path,default=Path('data/step35_holdout_64.csv'))
    p.add_argument('--dialogue',type=Path,default=Path('data/step35_dialogue_12.csv'))
    p.add_argument('--outdir',type=Path,default=Path('results/step35_holdout'))
    args=p.parse_args()
    if args.self_test:self_test();return
    rows=read_gold(args.gold)
    validate_gold(rows,approved=False)
    cases=read_csv(args.dialogue)
    validate_dialogue_bindings(cases,rows,require_approved=False)
    mpath=args.outdir/'frozen_manifest.json'
    if args.validate:
        print('VALIDATION PASS | Gold',len(rows),'| dialogue',len(cases),'| 홀드아웃 승인',
              dict(Counter(r['review_status'] for r in rows)), '| 도구 승인',
              dict(Counter(r['tool_rubric_status'] for r in rows)), '| 대화 승인',
              dict(Counter(c['rubric_approval'] for c in cases)))
        return
    if args.freeze or args.refreeze_before_evaluation:
        freeze(rows,cases,mpath,rebaseline=args.refreeze_before_evaluation);return
    if has_evaluation_outputs(args.outdir):
        raise SystemExit('이 홀드아웃의 첫 평가 산출물이 이미 존재합니다. 중복 평가/덮어쓰기를 중단합니다.')
    validate_gold(rows,approved=True)
    validate_dialogue_bindings(cases,rows,require_approved=True)
    frozen=check_freeze(rows,cases,mpath)
    catalog,outputs=predict_all(rows)
    metrics=calc_metrics(rows,outputs)
    projections,workflow=project_all(rows,outputs,catalog)
    dialogues,turns=evaluate_dialogue_scenarios(cases,rows,outputs,catalog)
    flat=[]
    for idx,r in enumerate(rows):
        flat.append({'id':r['id'],'text':r['text'],'gold_type':r['request_type'],'gold_labels':r['intent_labels'],
           **{f'{name}_type':outputs[name][idx]['request_type'] for name in outputs},
           **{f'{name}_labels':'|'.join(outputs[name][idx].get('intent_labels',[])) for name in outputs}})
    args.outdir.mkdir(parents=True,exist_ok=True)
    save_csv(args.outdir/'step35_classification_64.csv',flat)
    save_csv(args.outdir/'step35_workflow_64.csv',projections)
    save_csv(args.outdir/'step35_dialogue_12.csv',dialogues)
    save_csv(args.outdir/'step35_dialogue_turns.csv',turns)
    summary={'status':'ONE_TIME_NEW_HOLDOUT_AFTER_HUMAN_GOLD_APPROVAL',
       'created_utc':datetime.now(timezone.utc).isoformat(),
       'frozen_at':frozen['created_utc'],'cases':len(rows),'specific_cases':46,
       'gold_approval':dict(Counter(r['review_status'] for r in rows)),
       'tool_approval':dict(Counter(r['tool_rubric_status'] for r in rows)),
       'model_scores':metrics,'workflow_initial_display_diagnostics':workflow,
       'dialogue_scenarios':len(dialogues),
       'dialogue_pass':sum(r['status']=='PASS' for r in dialogues),
       'dialogue_review_needed':sum(r['status']!='PASS' for r in dialogues),
       'dialogue_question_turns':len(turns),
       'gold_source_hash':sha(args.gold),'dialogue_source_hash':sha(args.dialogue),
       'tool_edge_scoring':'active_cards_only',
       'dialogue_forbidden_edges_checked':True,'dialogue_tool_order_checked':True,
       'limitations':['AI 생성 후보 문장과 정답을 사람 검토 후 승인한 홀드아웃; 실제 사용자 문장 분포 대표성을 보장하지 않음',
         '웹 초기 화면 투영은 브라우저 클릭 테스트가 아님',
         '조건부 대안은 확정 선택/실행이 아님',
         '생물학적 적합성·입력 파일 확인·도구 실행 성공률을 측정하지 않음',
         '이 결과에 기반하여 수정하는 경우 이후 동일 홀드아웃 결과를 새 독립 성능으로 보고하지 않을 것']}
    (args.outdir/'step35_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('STEP35 일회성 평가 완료 | 모델 C 전체 파이프라인 요청 유형 ACC:',f"{metrics['C_full_pipeline']['type_accuracy']:.3f}",
        '| 분석목적 Macro-F1:',f"{metrics['C_full_pipeline']['intent_macro_f1']:.3f}")
    print('워크플로 필수 그룹 초기 표시:',workflow['required_groups_visible'],'/',workflow['required_groups'])
    print('대화 시나리오:',summary['dialogue_pass'],'/',len(dialogues),'PASS')
    print('결과 위치:',args.outdir)

if __name__=='__main__':main()
