"""STEP37 development-only positive AND negative-control regression tests.

All cases below are already inspected / hand-authored. Not a test of new users.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT/'src'
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents
from step37_request_type import decide_request_type
from step35_projector import load_ui, reset_seed, project

CATALOG = json.loads((ROOT/'configs/tool_catalog.json').read_text(encoding='utf-8'))


def predict(text, base=(), kind='SPECIFIC_TASK'):
    raw = {'request_type':kind, 'intent_labels':list(base),
           'intent_scores':{lab:0.8 if lab in base else 0.1 for lab in CATALOG['intents']}}
    return refine_workflow_intents(text, apply_scope_guard(text, refine_intents(text, raw)))


def test():
    expectation = [
      ('여러 암종에서 공통된 취약점을 찾는 장기 연구를 고민하고 있습니다. 어디서 시작하면 좋을까요?', 'BROAD_GOAL'),
      ('노화와 면역계의 연관성을 종합적으로 설명할 연구 주제를 잡아보려 합니다.', 'BROAD_GOAL'),
      ('몇 가지 유전자 이름을 적어 놨는데 다음에 어떤 분석이 필요한지 판단이 안 돼요.', 'NEEDS_CLARIFICATION'),
      ('팀이 만든 결과 표를 받았습니다. 여기에서 뭘 찾아야 할까요?', 'NEEDS_CLARIFICATION'),
      ('단백질 파일이 있다고만 들었어요. 무슨 작업을 하면 되는지 정하지 않았습니다.', 'NEEDS_CLARIFICATION'),
      ('연구실에서 분자 관련 데이터를 받았는데 정량 분석인지 시각화인지 아직 결정하지 않았습니다.', 'NEEDS_CLARIFICATION'),
      ('동아리 송년회에서 틀 배경음악 플레이리스트를 추천해 주세요.', 'OUT_OF_SCOPE'),
      ('생체 데이터를 모아 장기 연구의 방향부터 정하고 싶습니다.', 'BROAD_GOAL'),
      ('유전자 명단은 있는데 어떤 분석이 필요한지 아직 판단이 안 됩니다.', 'NEEDS_CLARIFICATION'),
      ('RNA seq 자료를 받았는데 어떤 분석을 할지 아직 모르겠습니다.', 'NEEDS_CLARIFICATION'),
      ('보유한 단백질 자료로 뭘 찾아야 할까요?', 'NEEDS_CLARIFICATION'),
      ('내년 송년회 음악 추천 부탁해요.', 'OUT_OF_SCOPE'),
    ]
    for text, expected in expectation:
        result = predict(text)
        assert result['request_type'] == expected, (text, expected, result)
        assert not result.get('intent_labels'), (text, result)
        assert result['workflow_context'].get('type_override_reason'), text

    non_overrides = [
      '차등발현 분석으로 DEG를 찾으려 하는데 비교군을 아직 정하지 않았습니다.',
      '여러 암종 연구를 하며 정상군 대비 RNA-seq 차등 발현 분석을 수행하고 싶어요.',
      '연구 방향을 논의하면서 WGCNA 모듈을 계산하겠습니다.',
      '단백질의 3D 구조를 시각화하고 싶지만 구조 파일은 아직 없습니다.',
      '송년회 발표 자료에 쓸 유전자 DEG 분석 결과를 구하려 합니다.',
      'WGCNA 분석을 하기로 했는데 샘플 수는 아직 정하지 않았습니다.',
      '연구실에서 받은 표적 단백질에 AutoDock Vina로 도킹하고자 합니다.',
      'MD 시뮬레이션을 돌리려는데 파라미터를 아직 정하지 않았습니다.',
    ]
    for text in non_overrides:
        assert decide_request_type(text,'SPECIFIC_TASK') is None, text
    for text in ('ATAC-seq peak calling으로 열린 염색질을 탐색하고 싶습니다.',
                 '16S rRNA 기반으로 미생물 군집 조성을 분석합니다.'):
        p = predict(text)
        assert p['request_type'] == 'OUT_OF_SCOPE', (text,p)
    for t in ('BROAD_GOAL','NEEDS_CLARIFICATION','OUT_OF_SCOPE'):
        assert decide_request_type('송년회 플레이리스트 추천',t) is None

    ui=load_ui(ROOT)
    # Alternative does not mean both tools are selected.
    p=predict('PDB 단백질 구조를 회전하면서 잔기 색을 바꿔 보고 싶어요.',base=['STRUCTURE_VIS'])
    ordered=reset_seed(ui,'PDB 단백질 구조를 회전하면서 잔기 색을 바꿔 보고 싶어요.',p,CATALOG)
    pj=project(ui,ordered,p,CATALOG,dict(ui.session.bio_answers))
    assert {'pymol','py3dmol'}<=set(pj['visible_tool_ids']),pj
    assert pj['unambiguous_active_tool_ids']==[],pj
    assert sorted(['pymol','py3dmol']) in [sorted(x) for x in pj['unresolved_active_alternative_groups']],pj

    # Conditional Vina viewer must not become an 'active' final recommendation.
    t='단백질 결합 부위에 리간드를 도킹해 결합 포즈를 계산하려 합니다.'
    p=predict(t,base=['DOCKING'])
    ordered=reset_seed(ui,t,p,CATALOG)
    pj=project(ui,ordered,p,CATALOG,dict(ui.session.bio_answers))
    assert 'autodock_vina' in pj['unambiguous_active_tool_ids'],pj
    assert 'pymol' in pj['visible_tool_ids'] and 'pymol' not in pj['active_tool_candidate_ids'],pj

    print(f'PASS: STEP37 request-type positives {len(expectation)}, negative controls {len(non_overrides)+2+3}, tool-state checks 2')


if __name__=='__main__':test()
