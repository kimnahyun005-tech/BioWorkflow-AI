"""Semantic and negative-control tests, never independent accuracy claims."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'src'
if str(SRC) not in sys.path:sys.path.insert(0,str(SRC))
from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents
from step35_projector import load_ui,reset_seed,project

CATALOG=json.loads((ROOT/'configs'/'tool_catalog.json').read_text(encoding='utf-8'))
LABELS=list(CATALOG['intents'])
UI=load_ui(ROOT)

def predict(text, base=(), kind='SPECIFIC_TASK'):
    raw={'request_type':kind,'intent_labels':list(base),
         'intent_scores':{k:(0.83 if k in base else 0.10) for k in LABELS} if kind=='SPECIFIC_TASK' else {}}
    return refine_workflow_intents(text,apply_scope_guard(text,refine_intents(text,raw)))

def assert_case(title,text,base=(),required=(),missing=(),kind='SPECIFIC_TASK',hints=None,tools=(),forbidden=()):
    p=predict(text,base,kind)
    got=set(p['intent_labels'])
    assert p['request_type']==kind,(title,'type',p['request_type'],kind)
    assert set(required)<=got,(title,'missing',set(required)-got,p)
    assert not(got&set(missing)),(title,'extra',got&set(missing))
    ordered=reset_seed(UI,text,p,CATALOG)
    a=dict(UI.session.bio_answers)
    for k,v in (hints or {}).items():assert a.get(k)==v,(title,k,a)
    proj=project(UI,ordered,p,CATALOG,a)
    visible=set(proj['visible_tool_ids'])
    assert set(tools)<=visible,(title,'tools missing',set(tools)-visible,visible)
    assert not (visible&set(forbidden)),(title,'forbidden tools',visible&set(forbidden))
    return p,a


def main():
    test_cases=[
        ('일반 raw read count 비교',
         '쥐 심장 조직에서 시술 전후의 raw read count 표를 확보했어요. 차이가 유의한 전사체를 골라낼 방법이 필요합니다.',
         (),('DEG',),(), {'expression':'counts'},('limma',),()),
        ('카운트 미보유', '원시 카운트 표가 아직 없습니다. 차등 발현 분석을 시작하려면?',('DEG',),('DEG',),(),{},('limma',),()),
        ('공변동 모듈', '전사체 데이터의 공변동 유전자 집단을 모듈로 나누려고 합니다.',(),('COEXPRESSION',),('DEG',),{},('wgcna',),()),
        ('상관 유전자 군집', '발현행렬에서 서로 높은 상관을 보이는 유전자 군집을 만들려고 합니다.',('DEG',),('COEXPRESSION',),('DEG',),{'coexp_data':'yes'},('wgcna',),()),
        ('WGCNA와 DEG 동시 요청', '처리군별 변동 유전자를 검정하면서 별도로 샘플 발현 행렬에서 WGCNA 모듈을 구성합니다.',('DEG',),('DEG','COEXPRESSION'),(),{'coexp_data':'yes'},('wgcna','limma'),()),
        ('미지 약리 표적', '새로 제조한 페놀 유도체의 잠재적 약리 표적을 구조식으로 예측하고 싶습니다.',(),('COMPOUND_TARGET',),(),{'target_mode':'predict'},('swisstargetprediction',),()),
        ('표적 예측 후 도킹', '후보 분자의 예측 표적을 찾고 그 단백질에 도킹한 뒤 신규 MD 시뮬레이션을 하겠습니다.',(),('COMPOUND_TARGET','DOCKING','MD'),(),{'target_mode':'predict','md_mode':'simulate'},('swisstargetprediction','autodock_vina','openmm'),()),
        ('기존 그래프 중심성', '이미 STRING에서 얻은 상호작용 그래프가 있습니다. 중심성이 높은 단백질을 뽑으려면?',('PPI',),('PPI',),(),{'ppi_scope':'hub'},('cytoscape','cytonca'),('string',)),
        ('네트워크 신규 구축', 'STRING에서 새로운 PPI 상호작용 네트워크를 구축하고 허브를 분석할 겁니다.',('PPI',),('PPI',),(),{'ppi_scope':'hub'},('string','cytoscape'),()),
        ('XTC GRO RMSF', '기존에 만들어 둔 XTC 궤적과 GRO 토폴로지가 있습니다. 백본 RMSF를 계산하고 싶습니다.',(),('MD',),(),{'md_mode':'analyze','md_metric':'rmsf','md_files':'both'},('mdanalysis',),('openmm',)),
        ('DCD RMSD', 'GROMACS에서 만든 DCD 파일과 호환 좌표 정보로 시간별 RMSD를 산출하고 싶습니다.',(),('MD',),(),{'md_mode':'analyze','md_metric':'rmsd'},('mdanalysis',),('openmm',)),
        ('MD 신규 시뮬레이션', '복합체로 새 MD 시뮬레이션을 수행하겠습니다.',('MD',),('MD',),(),{'md_mode':'simulate'},('openmm',),('mdanalysis',)),
        ('GO BP 과대표집', '그 유전자들의 GO biological process 편중을 검정하려고 합니다.',('DEG',),('ENRICHMENT',),(),{},('gprofiler',),()),
        ('경로 수준 enrichment', '유전자 리스트의 경로 수준 enrichment 결과를 확인할 겁니다.',(),('ENRICHMENT',),(),{},('gprofiler',),()),
        ('산물 상호작용', '발현 유전자의 산물에 대한 상호작용 연결망을 확인하려고 합니다.',(),('PPI',),(),{},('string',),()),
        ('웹 시각화', '브라우저에서 단백질 3D 구조를 회전하며 특정 잔기를 강조하고 싶어요.',('STRUCTURE_VIS',),('STRUCTURE_VIS',),(),{},('py3dmol',),('pymol',)),
        ('원시 카운트 앞으로 확보', 'RNA-seq 원시 count 표는 내일 확보할 예정이고, 차등발현 분석을 할 계획입니다.',('DEG',),('DEG',),(),{},('limma',),()),
    ]
    for t,text,base,required,missing,hints,tools,forbidden in test_cases:
        assert_case(t,text,base,required,missing,hints=hints,tools=tools,forbidden=forbidden)
    p=predict('유전자 목록이 있지만 연구 목표가 아직 미정입니다.')
    assert p['request_type']=='NEEDS_CLARIFICATION',p
    # Same semantic text must not be converted into a specific supported task.
    for text,kind in [('질환 기전을 파악하는 연구를 기획하고 싶습니다.','BROAD_GOAL'),
                      ('ATAC-seq 염색질 접근성 분석을 하겠습니다.','OUT_OF_SCOPE')]:
        p=predict(text,(),kind)
        assert p['request_type']==kind and not p['intent_labels'],p
    # Further boundary checks on completed/pending inputs
    p,a=assert_case('future gene list',
      '질환 연관 유전자 목록을 먼저 정리한 다음 그 유전자들로 GO enrichment를 진행합니다.',
      ('DISEASE_GENE','ENRICHMENT'),('DISEASE_GENE','ENRICHMENT'))
    assert a.get('gene_list')!='yes',a
    print('PASS: STEP36 semantic development/negative-control checks',len(test_cases)+4)

if __name__=='__main__':main()
