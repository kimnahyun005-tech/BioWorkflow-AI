"""STEP 38: conservative action-mode cues for existing BioWorkflow UI.

Developed after viewing STEP35 errors. Returns only *inferred UI answers*:
  target_mode_hint, ppi_scope_hint, md_mode_hint.
Never changes intent labels, model parameters, completed subtasks, or proof of file validity.
The archived STEP35 dataset is DEVELOPMENT data for this revision.
"""
from __future__ import annotations

import re
import unicodedata


def has(sentence: str, pattern: str) -> bool:
    return re.search(pattern, sentence, re.IGNORECASE) is not None


def infer_step38_context(text: str, labels, existing_context=None) -> dict:
    """Infer only unambiguous *actions* not already inferred upstream.

    Do not infer a completed experiment, file availability, species suitability,
    target validity or user selection of an alternative tool.
    """
    s = unicodedata.normalize('NFKC', text)
    labels = set(labels)
    current = existing_context or {}
    hints = {}

    if 'COMPOUND_TARGET' in labels and not current.get('target_mode_hint'):
        # Experimental/assay RECORD RETRIEVAL in ChEMBL. A mention of ChEMBL
        # without a retrieval action or assay description is insufficient.
        chembl_existing = has(s,
            r'(?<![A-Za-z])ChEMBL(?![A-Za-z]).{0,100}'
            r'(?:IC\s*50|EC\s*50|Ki\b|Kd\b|활성\s*(?:측정|값|기록|데이터)|'
            r'실험\s*(?:값|정보|결과)|축적된\s*(?:측정|기록)|기존\s*(?:표적|데이터))'
            r'.{0,90}(?:조회|검색|정리|확인|가져오|모으|추출|조사|찾)|'
            r'(?<![A-Za-z])ChEMBL(?![A-Za-z]).{0,65}(?:조회|검색|기록\s*확인)')
        # New candidate target prediction from a compound (not disease-gene work).
        predict = has(s,
            r'(?:신규|새로운|미지|잠재적|새로\s*(?:합성|만든)).{0,75}'
            r'(?:저분자|소분자|화합물|리간드|분자).{0,65}'
            r'(?:표적|타겟|단백질).{0,35}(?:후보|예측|계산|제안|추정|좁히|발굴)|'
            r'(?:저분자|소분자|화합물|분자).{0,85}'
            r'(?:표적|타겟)\s*후보.{0,38}(?:계산|제안|추정|찾|예측|추천)|'
            r'(?:분자|화합물|저분자).{0,85}(?:표적|타겟).{0,25}'
            r'(?:계산으로|인\s*실리코|in\s*silico).{0,30}(?:제안|예측|추정)')
        if has(s, r'(?:표적|타겟).{0,18}(?:예측|후보|계산).{0,22}(?:제외|안\s*하|하지\s*않|필요\s*없)'):
            predict = False
        if has(s, r'(?<![A-Za-z])ChEMBL(?![A-Za-z]).{0,45}(?:제외|대신|쓰지\s*않|사용하지\s*않|말고|안\s*쓰)'):
            chembl_existing = False
        if predict and chembl_existing:
            hints['target_mode_hint'] = 'both'
        elif predict:
            hints['target_mode_hint'] = 'predict'
        elif chembl_existing:
            hints['target_mode_hint'] = 'existing'

    if 'PPI' in labels and not current.get('ppi_scope_hint'):
        # '후보 허브를 정리' or '중심성 순위화' is a hub task, not just edges.
        hub_task = has(s,
            r'(?:허브|hub|중심성|centrality|네트워크\s*핵심\s*단백질)'
            r'.{0,45}(?:정리|도출|순위|선정|비교|분석|점수|계산|추출|뽑|선별|찾|확인)|'
            r'(?:정리|도출|순위|선정|분석|점수|계산|추출|뽑|선별|찾)'
            r'.{0,42}(?:허브|hub|중심성|centrality)')
        if has(s, r'(?:허브|hub|중심성|centrality).{0,30}(?:제외|하지\s*않|안\s*하|필요\s*없|말고)'):
            hub_task = False
        if hub_task:
            hints['ppi_scope_hint'] = 'hub'

    if 'MD' in labels and not current.get('md_mode_hint'):
        # A future/new run MUST be explicitly requested. Distinguish generating
        # a trajectory (simulation output) from analysing that trajectory.
        new_run = has(s,
            r'(?:새|새로|새로운|신규|다시|추가\s*로).{0,40}'
            r'(?:분자\s*동역학|MD\b|시뮬레이션|trajectory|궤적)'
            r'.{0,65}(?:돌리|돌려|실행|수행|시작|진행|생성|만들|계산|얻|뽑|획득)|'
            r'(?:분자\s*동역학|MD\b|시뮬레이션).{0,36}'
            r'(?:새로|새롭게|신규|다시).{0,30}(?:돌리|돌려|생성|수행|실행)|'
            r'(?:새|새로운|신규)\s*(?:MD\s*)?(?:trajectory|궤적).{0,30}(?:생성|만들|획득)')
        # Never redo a past finished run, or one explicitly excluded.
        if has(s,
            r'(?:시뮬레이션|MD\b).{0,30}(?:완료|끝났|끝냈|마쳤|돌렸|수행했)|'
            r'(?:시뮬레이션|MD\b).{0,35}(?:안\s*하|하지\s*않|제외|불필요|하지\s*말)|'
            r'(?:새\s*(?:MD|시뮬레이션)).{0,30}(?:안\s*돌리|돌리지\s*않|하지\s*않)'):
            new_run = False
        # A subsequent trajectory analysis needs a metric/statistical action;
        # 'create a trajectory' alone is NOT trajectory analysis.
        trajectory_analysis = has(s,
            r'(?:RMSD|RMSF|궤적|trajectory).{0,95}'
            r'(?:통계|분석|평가|지표|변동성|변화\s*(?:량|분석|통계)|구조\s*변화\s*통계)|'
            r'(?:궤적|trajectory).{0,70}(?:구조\s*변화|잔기\s*변동|안정성).{0,32}'
            r'(?:통계|분석|계산|평가|확인)|'
            r'(?:RMSD|RMSF).{0,40}(?:분석|계산|구하|산출)')
        if new_run and trajectory_analysis:
            hints['md_mode_hint'] = 'both'
        elif new_run:
            hints['md_mode_hint'] = 'simulate'
        # For existing-trajectories the established STEP36 detector owns
        # 'analyze' (no new broad inference here).

    return hints
