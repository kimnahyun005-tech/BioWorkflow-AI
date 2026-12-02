"""STEP36 DEVELOPMENT-ONLY replay of archived STEP35 model-C predictions.

This script does not call the trained model, does not modify the frozen manifest,
does not rerun the STEP35 one-time evaluation, and does not establish generalization.
Uses archived model C *raw labels* and the revised pipeline, solely to diagnose
postprocessing changes on cases that were already inspected during development.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path: sys.path.insert(0,str(SRC))
from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents

FROZEN_CLASSIFICATION_SHA256 = '78ef1e316ae7026ebf69fb2018bc7d7b894820c394281a0134d47b6aa70593ab'

LABELS = ('COEXPRESSION', 'COMPOUND_TARGET', 'DEG', 'DISEASE_GENE',
          'DOCKING', 'ENRICHMENT', 'MD', 'PPI', 'STRUCTURE_VIS')


def read_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def replay(raw):
    assert raw['C_type'] in {'SPECIFIC_TASK','BROAD_GOAL','NEEDS_CLARIFICATION','OUT_OF_SCOPE'}
    selected=[x for x in raw['C_labels'].split('|') if x]
    scores={l:(0.80 if l in selected else 0.10) for l in LABELS} if raw['C_type']=='SPECIFIC_TASK' else {}
    prediction={'request_type':raw['C_type'], 'intent_labels': selected,
                'intent_scores': scores, 'type_confidence':0.5}
    return refine_workflow_intents(raw['text'],apply_scope_guard(raw['text'],refine_intents(raw['text'],prediction)))


def run(classification,gold,scenario,output_dir):
    # Existing holdout / approval remains strictly read-only.
    actual_sha = hashlib.sha256(Path(classification).read_bytes()).hexdigest()
    if actual_sha != FROZEN_CLASSIFICATION_SHA256:
        raise ValueError('STEP35 최초 예측 결과의 해시가 다릅니다. 원본 step35_classification_64.csv를 사용해 주세요.')
    original=read_csv(classification)
    rows=read_csv(gold)
    cases=read_csv(scenario)
    if len(original)!=64 or len(rows)!=64 or len(cases)!=12:
        raise ValueError('예상한 STEP35 데이터 행 수가 아닙니다. 원본을 확인하십시오.')
    if [x['id'] for x in original]!=[x['id'] for x in rows]:
        raise ValueError('분류 출력과 Gold ID 정렬이 불일치합니다.')
    if any(x['text']!=y['text'] for x,y in zip(original,rows)):
        raise ValueError('원문 질문이 STEP35 결과와 일치하지 않습니다.')
    predicted=[replay(r) for r in original]
    # Do not use labels we want to evaluate as postprocessing inputs.
    comparison=[]
    for record, pred in zip(original, predicted):
        comparison.append({
            'id':record['id'],'gold_type':record['gold_type'],
            'gold_labels':record['gold_labels'],
            'frozen_step35_type':record['C_full_pipeline_type'],
            'frozen_step35_labels':record['C_full_pipeline_labels'],
            'step36_replay_type':pred['request_type'],
            'step36_replay_labels':'|'.join(pred['intent_labels']),
            'note':'개발 회귀용 재생 결과 · 독립 일반화 점수 아님',
        })
    catalog=json.loads((ROOT/'configs'/'tool_catalog.json').read_text(encoding='utf-8'))
    # Reuse the original evaluator's reporting functions, NOT its one-time --evaluate command.
    import evaluate_step35_holdout as original_eval
    original_eval.ROOT=ROOT
    projections,totals=original_eval.project_all(rows,{'C_full_pipeline':predicted},catalog)
    dialog_results,turns=original_eval.evaluate_dialogue_scenarios(
        cases,rows,{'C_full_pipeline':predicted},catalog)
    changed=[r for r in comparison if r['step36_replay_labels'] != r['frozen_step35_labels']
             or r['step36_replay_type'] != r['frozen_step35_type']]
    specific=[r for r in comparison if r['gold_type']=='SPECIFIC_TASK']
    exact=sum(set(filter(None,r['step36_replay_labels'].split('|')))
              == set(filter(None,r['gold_labels'].split('|'))) for r in specific)
    summary={
        'status':'STEP36_DEVELOPMENT_REGRESSION_ONLY',
        'warning':'STEP35를 분석한 후 수정한 코드의 재생 검사입니다. 새로운 독립 성능이 아닙니다.',
        'model_execution':'NO_MODEL_LOADED; archived model C labels replayed',
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'source_classification':str(Path(classification)),
        'cases':len(comparison),
        'replay_label_exact_on_development':f'{exact}/{len(specific)}',
        'changed_from_frozen':len(changed),
        'required_groups_visible':sum(int(r['required_groups_visible']) for r in projections),
        'required_groups':sum(int(r['required_groups']) for r in projections),
        'dialogue_pass':sum(r['status']=='PASS' for r in dialog_results),
        'dialogue_cases':len(dialog_results),
        'dialogue_failed':{r['scenario_id']:json.loads(r['issues_json']) for r in dialog_results if r['status']!='PASS'},
        'future_test':'최종 일반화 평가는 새로 수집한 사용자 문장과 독립 수동 정답으로 진행해야 합니다.'
    }
    output_dir=Path(output_dir)
    save_csv(output_dir/'step36_label_comparison_DEVELOPMENT.csv',comparison)
    save_csv(output_dir/'step36_workflow_DEVELOPMENT.csv',projections)
    save_csv(output_dir/'step36_dialogue_DEVELOPMENT.csv',dialog_results)
    save_csv(output_dir/'step36_dialogue_turns_DEVELOPMENT.csv',turns)
    (output_dir/'step36_summary_DEVELOPMENT.json').write_text(
        json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('STEP36 개발 회귀 재생 완료 | 분류 라벨 변경:',len(changed),
          '| 필수 그룹 표시:',summary['required_groups_visible'],'/',summary['required_groups'],
          '| 대화:',summary['dialogue_pass'],'/',summary['dialogue_cases'])
    print('실제 모델 재학습/독립 테스트 아님. 출력:',output_dir)
    return summary


def main():
    ap=argparse.ArgumentParser(description='STEP36 development regression replay, never new holdout')
    ap.add_argument('--classification',default=str(ROOT/'results/step35_holdout/step35_classification_64.csv'))
    ap.add_argument('--gold',default=str(ROOT/'data/step35_holdout_64.csv'))
    ap.add_argument('--scenarios',default=str(ROOT/'data/step35_dialogue_12.csv'))
    ap.add_argument('--out',default=str(ROOT/'results/step36_development'))
    args=ap.parse_args()
    run(args.classification,args.gold,args.scenarios,args.out)
if __name__=='__main__':main()
