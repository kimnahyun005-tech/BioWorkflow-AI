"""STEP 34-3 regression checks. No trained model or browser is used.

Run from project root: python src/test_step34_3.py
"""
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluate_dialogue_step34_3 import load_app_decisions
from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents

CATALOG = json.loads((ROOT / 'configs' / 'tool_catalog.json').read_text(encoding='utf-8'))
LABELS = list(CATALOG['intents'])
UI = load_app_decisions(ROOT)


def case(text, provided_labels=(), model_type='SPECIFIC_TASK'):
    raw = {'request_type': model_type, 'type_confidence': 0.68,
           'intent_labels': list(provided_labels),
           'intent_scores': {label: 0.70 if label in provided_labels else 0.10 for label in LABELS}}
    prediction = refine_intents(text, raw)
    prediction = apply_scope_guard(text, prediction)
    prediction = refine_workflow_intents(text, prediction)
    UI.session.bio_answers = {}
    UI.session.bio_inferred_answers = {}
    UI.app['seed_answers_from_query'](text, prediction)
    return prediction, dict(UI.session.bio_answers)


def check(title, text, labels=(), expected_type='SPECIFIC_TASK', inferred=None, absent=()):
    pred, answers = case(text, labels, 'OUT_OF_SCOPE' if title == '식물 기전 광의 목표' else 'SPECIFIC_TASK')
    assert pred['request_type'] == expected_type, (title, pred['request_type'], expected_type)
    for k, val in (inferred or {}).items():
        assert answers.get(k) == val, (title, k, answers)
    for k in absent:
        assert k not in answers, (title, 'over-inferred', k, answers)
    print('PASS:', title)


def main():
    check('원시 count 명시 보유',
          '환자군 18명과 대조군 20명의 RNA-seq 원시 카운트가 있습니다. 통계적으로 발현이 달라진 유전자를 선별하려면 어떤 분석을 수행해야 합니까?',
          ['DEG'], inferred={'expression':'counts'})
    check('원시 count 아직 미보유',
          'RNA-seq 원시 카운트가 아직 없습니다. 발현 차이를 검정하려면?',
          ['DEG'], absent=('expression',))
    check('원시 count 앞으로 확보',
          'RNA-seq 원시 카운트를 확보할 예정입니다. 차등발현 분석을 하려면?',
          ['DEG'], absent=('expression',))
    check('샘플 발현행렬 사용 명시',
          '여러 독립 샘플에서 유전자 발현을 측정했습니다. 샘플별 발현 행렬을 사용해 유전자들을 공동발현 모듈로 묶겠습니다.',
          ['COEXPRESSION'], inferred={'coexp_data':'yes'})
    check('발현행렬 아직 확보 전',
          'WGCNA를 사용하려고 샘플별 발현 행렬을 확보해야 합니다.',
          ['COEXPRESSION'], absent=('coexp_data',))
    check('이미 선별한 유전자 80개',
          '선별해 둔 80개 유전자가 어떤 GO biological process에 과대표집되어 있는지 검정하려 합니다.',
          ['ENRICHMENT'], inferred={'gene_list':'yes'})
    check('선행 DEG 결과 예정은 보유 아님',
          '환자군과 건강한 대조군 사이의 RNA-seq 발현 차이를 검정하고, 추출된 유전자 집합의 GO 항목도 통계적으로 확인하려 합니다.',
          ['DEG','ENRICHMENT'], absent=('gene_list','expression'))
    check('앞으로 정리할 목록은 upstream',
          '질환 연관 유전자 목록을 정리하고, 그 유전자 집합의 pathway enrichment도 수행하고 싶습니다.',
          ['DISEASE_GENE','ENRICHMENT'], inferred={'gene_list':'upstream'})
    check('목표는 넓은 연구 기획',
          '면역질환 환자의 예후와 분자적 특징을 통합적으로 설명할 수 있는 연구를 기획하고 있습니다.',
          expected_type='BROAD_GOAL')
    check('식물 기전 광의 목표',
          '식물이 염분 스트레스에 적응하는 기전을 유전체 수준에서 이해하고 싶습니다.',
          expected_type='BROAD_GOAL')
    check('기획이라도 명시적 DEG 분석은 구체 작업',
          '암 연구를 기획하며 RNA-seq 차등발현 분석을 먼저 진행하려고 합니다.',
          ['DEG'], expected_type='SPECIFIC_TASK')
    check('미지원 ATAC-seq 요청은 거절',
          '식물의 기전을 이해하려고 ATAC-seq 염색질 접근성 피크 분석을 진행하려 합니다.',
          expected_type='OUT_OF_SCOPE')
    check('연구 목표 아직 미정',
          '정리해 둔 유전자 관련 자료가 있습니다. 목표는 아직 정하지 못했는데 무엇을 먼저 해야 할까요?',
          expected_type='NEEDS_CLARIFICATION')
    check('기존 MD 시뮬레이션 뒤 RMSD 분석',
          '도킹이랑 MD 시뮬레이션은 이미 끝났어. 저장된 trajectory와 topology 파일로 RMSD만 계산하고 싶은데 어떤 툴이 필요해?',
          ['MD'], inferred={'md_mode':'analyze','md_files':'both','md_metric':'rmsd'})
    check('브라우저 구조 시각화',
          '도킹은 수행하지 않고 PyMOL에서 단백질 입체구조 그림만 저장하겠습니다.',
          ['STRUCTURE_VIS'], expected_type='SPECIFIC_TASK')
    print('PASS: 15 STEP34-3 regression checks (mock classifier)')


if __name__ == '__main__':
    main()
