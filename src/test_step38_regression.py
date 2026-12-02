"""STEP38 development/negative-control tests, not independent holdout scoring.

Test both the correction and cases that must NOT be auto-selected. Any tests
named H0xx refer to cases already inspected after the STEP35 evaluation.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'src'
if str(SRC) not in sys.path:sys.path.insert(0,str(SRC))
from step38_context_hints import infer_step38_context
from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents
from step35_projector import load_ui, reset_seed, project, maximum_group_matching

CAT=json.loads((ROOT/'configs/tool_catalog.json').read_text(encoding='utf-8'))
UI=load_ui(ROOT)


def predict(text,labels):
    raw={'request_type':'SPECIFIC_TASK','intent_labels':list(labels),
         'intent_scores':{k:0.8 if k in labels else 0.1 for k in CAT['intents']}}
    return refine_workflow_intents(text,apply_scope_guard(text,refine_intents(text,raw)))


def state(text,labels):
    result=predict(text,labels)
    assert result['request_type']=='SPECIFIC_TASK',result
    ordered=reset_seed(UI,text,result,CAT)
    p=project(UI,ordered,result,CAT,dict(UI.session.bio_answers))
    return result,p


def test():
    positives=[
        ('ChEMBL existing', 'ChEMBL에서 리간드 A에 대해 축적된 IC50 측정치와 매칭되는 표적 단백질을 정리할 예정이에요.',('COMPOUND_TARGET',),'target_mode','existing',('chembl',)),
        ('허브 정리', '수용체 신호 경로의 단백질 목록으로 상호작용 연관성을 확인하고 후보 허브를 정리하려 합니다.',('PPI',),'ppi_scope','hub',('string','cytoscape','cytonca')),
        ('새 분자 동역학', '용매화된 단백질 시스템을 준비해 뒀습니다. 새 분자동역학 시뮬레이션을 돌려 궤적을 만들어야 합니다.',('MD',),'md_mode','simulate',('openmm',)),
        ('새 MD 궤적 + 통계', '수용체-리간드 복합체의 평형화가 끝났고, 이제 새 MD trajectory를 생성한 뒤 구조 변화 통계를 내고 싶어.',('MD',),'md_mode','both',('openmm','mdanalysis')),
        ('저분자 신규 타겟 계산', '질환 유전자 탐색은 제외하고, 신규 저분자 표적 후보를 계산으로 제안받아 해당 단백질 수용체에 분자 도킹을 진행하려 합니다.',('COMPOUND_TARGET','DOCKING'),'target_mode','predict',('swisstargetprediction','autodock_vina')),
        ('다른 화합물 기존 활성값', 'ChEMBL 데이터베이스에 기록된 EC50 값과 화합물 표적 정보를 정리하고 싶습니다.',('COMPOUND_TARGET',),'target_mode','existing',('chembl',)),
        ('허브 순위화', 'PPI 그래프에서 중심성을 점수로 계산해 허브 순위를 정리하고 싶어요.',('PPI',),'ppi_scope','hub',('cytoscape','cytonca')),
        ('MD 신규 생성 후 RMSF', '새 MD 시뮬레이션을 수행하고 출력 궤적의 RMSF를 계산하겠습니다.',('MD',),'md_mode','both',('openmm','mdanalysis')),
    ]
    for title,txt,labels,key,value,tools in positives:
        pred,p=state(txt,labels)
        assert p['answers'].get(key)==value,(title,p['answers'],pred.get('workflow_context'))
        active=set(p['active_tool_candidate_ids'])
        assert set(tools)<=active,(title,tools,active,p)

    negatives=[
        ('ChEMBL 이름만 언급', '화합물의 표적을 찾을 건데 ChEMBL이 뭔지 모르겠습니다.',('COMPOUND_TARGET',),'target_mode'),
        ('허브는 제외', 'STRING의 연결만 확인하고 허브 분석은 하지 않겠습니다.',('PPI',),'ppi_scope'),
        ('기존 MD 완료', 'MD 시뮬레이션을 이미 마쳤고 저장된 궤적의 RMSD만 계산하고 싶습니다.',('MD',),'md_mode'),
        ('새 MD 없이 기존', '새 MD 시뮬레이션을 돌리지 않고 기존 궤적에서 RMSD를 분석하겠습니다.',('MD',),'md_mode'),
        ('시뮬레이션 추후', '신규 MD 시뮬레이션은 당분간 하지 않고 현재 결과 파일만 확인합니다.',('MD',),'md_mode'),
        ('미정된 연구계획', '화합물 관련 프로젝트 방향만 기획 중입니다. 아직 목표는 정하지 않았습니다.',('COMPOUND_TARGET',),'target_mode'),
        ('파일 보유 주장 금지', '새 MD 시뮬레이션을 돌리려고 하는데 아직 초기 구조가 없습니다.',('MD',),'md_files'),
    ]
    for title,txt,labels,key in negatives:
        hints=infer_step38_context(txt,labels,{})
        assert key not in hints,(title,hints)
    # Existing confirmed hints must never be overwritten.
    for key,existing in [('target_mode_hint','predict'),('ppi_scope_hint','edges'),('md_mode_hint','analyze')]:
        labels=['COMPOUND_TARGET'] if key.startswith('target') else ['PPI'] if key.startswith('ppi') else ['MD']
        txt='ChEMBL에서 IC50 값을 정리합니다. 후보 허브를 정리합니다. 새 MD 시뮬레이션을 돌립니다.'
        assert key not in infer_step38_context(txt,labels,{key:existing}),key
    # New context must not promote a broad / unsupported task or mutate labels.
    broad=predict('장기적인 기전 연구 방향을 고민하고 있는데 어떤 과제부터 시작하면 좋을까요?',())
    assert broad['request_type']!='SPECIFIC_TASK' and not broad['intent_labels'],broad
    out=predict('ATAC-seq peak calling을 하고 싶습니다.',())
    assert out['request_type']=='OUT_OF_SCOPE' and not out['intent_labels'],out
    print(f'PASS: STEP38 {len(positives)} positive, {len(negatives)} negative, 3 precedence, 2 scope controls')


if __name__=='__main__':test()
