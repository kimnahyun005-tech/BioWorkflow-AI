"""STEP 37: conservative request-type correction for *development* regression.

These patterns are intentionally narrow.  They are not a replacement for the
learned classifier, cannot estimate calibrated class probabilities, and should
not be evaluated as independent accuracy on previously inspected sentences.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional, Tuple


def _n(text: str) -> str:
    return unicodedata.normalize('NFKC', str(text or ''))


def _m(text: str, pattern: str) -> bool:
    return bool(re.search(pattern, text, re.IGNORECASE))


# Not all words like '분석', '질환', '유전자' identify a concrete operation.
# Require a named method, a requested measurable output, or a concrete action.
SPECIFIC_OPERATION = (
    r'(?<![A-Za-z])(?:DEG|WGCNA|GeneCards|ChEMBL|SwissTargetPrediction|'
    r'STRING|g:Profiler|AutoDock|Vina|PyMOL|py3Dmol|OpenMM|MDAnalysis|'
    r'RMSD|RMSF)(?![A-Za-z])|'
    r'(?:차등\s*발현|공동\s*발현|공발현|풍부도|과대표집|enrichment|'
    r'도킹|분자\s*동역학|MD\s*시뮬레이션|RNA[\s-]*seq).{0,65}'
    r'(?:수행|계산|분석|예측|추정|선별|찾|만들|진행|실행|하고\s*싶|하려)|'
    r'(?:계산|검정|시뮬레이션|예측|도킹|시각화|확인|생성).{0,45}'
    r'(?:RMSD|RMSF|발현\s*차이|GO|KEGG|결합\s*포즈|경로\s*풍부도)|'
    r'(?:구조|단백질|리간드).{0,30}(?:시각화|그림\s*저장|잔기\s*강조|색으로\s*표시)|'
    r'(?:표적|타겟).{0,25}(?:예측|찾아|발굴)|'
    r'(?:허브|중심성).{0,20}(?:계산|분석|순위|선별|찾)'
)

# A direct admission that the next operation / goal has not been chosen.
# Alternative names ('quantification or visualization?') do not constitute a
# choice; the explicit uncertainty takes priority over generic tool mentions.
UNCLEAR_GOAL = (
    r'(?:목표|목적|작업|분석\s*방향).{0,30}(?:아직\s*)?(?:정하(?:지|지\s*못)|미정|불명확|모르|없)|'
    r'(?:무슨|어떤)\s*(?:작업|분석|방법).{0,45}(?:정하지|결정하지|판단이\s*안|모르|필요한지)|'
    r'(?:분석|작업|연구\s*목표)(?:은|을|는|이)?\s*.{0,15}(?:아직\s*)?(?:정하지|결정하지|모르|미정)|'
    r'(?:분석|작업).{0,28}(?:필요한지|할지).{0,30}(?:판단이\s*안|결정하지|모르)|'
    r'(?:뭘|무엇을)\s*(?:찾아야|해야|분석해야)|'
    r'(?:무슨\s*작업을\s*하면|어디에\s*쓸지\s*모르)|'
    r'(?:정량\s*분석|분석).{0,35}(?:인지|또는|아니면|할지).{0,35}'
    r'(?:시각화|정량\s*분석).{0,35}(?:아직\s*)?(?:결정하지|정하지|모르)|'
    r'(?:시각화|정량\s*분석).{0,32}(?:인지|할지).{0,24}(?:결정하지|정하지)|'
    r'(?:목적\s*자체가\s*불명확|뭐부터\s*물어봐야)'
)

# The high-level research *direction* is sought rather than an operation.
BROAD_GOAL = (
    r'(?:장기\s*)?연구.{0,32}(?:고민|기획|구상|방향|주제|흐름)|'
    r'(?:연구|프로젝트|과제).{0,42}(?:주제|방향|큰\s*흐름).{0,35}(?:잡|정|알|고민|설계|구상)|'
    r'연구\s*주제.{0,30}(?:잡|정|구상|선택|찾)|'
    r'(?:연구\s*방향|연구\s*흐름|큰\s*연구\s*흐름).{0,30}(?:잡|정|설계|알)|'
    r'(?:기전|메커니즘).{0,60}(?:이해|규명|설명).{0,35}(?:연구|기획|주제)|'
    r'(?:어디서\s*시작하면|어디부터\s*시작하면).{0,30}(?:좋을|될까|되나)'
)

# Recognizable non-research consumer requests; must NOT fire when the same
# query contains a clearly requested supported bioinformatics operation.
PERSONAL_ACTIVITY = (
    r'(?:플레이\s*리스트|playlist|배경\s*음악|노래\s*추천|음악\s*추천)|'
    r'(?:동아리|송년회|생일\s*파티|회식).{0,60}(?:음악|노래|간식|게임\s*추천)|'
    r'(?:저녁\s*메뉴|점심\s*메뉴|여행\s*코스|옷\s*코디)'
)

# Explicit indecision that is about a parameter is not the same as no research
# task: 'I will run DEG but haven't chosen the reference group' remains SPECIFIC.
TASK_PARAMETER_UNDECIDED = (
    r'(?:DEG|차등\s*발현|공동\s*발현|WGCNA|RMSD|RMSF|도킹|시뮬레이션)'
    r'.{0,70}(?:기준|참조\s*구조|대조군|파라미터|결합\s*부위|샘플\s*수|원자\s*선택|파일\s*형식).{0,40}'
    r'(?:아직\s*)?(?:정하지|결정하지|모르)'
)


def decide_request_type(text: str, current_type: str, unsupported_tasks=()) -> Optional[Tuple[str, str]]:
    """Return (new_type, explainable_reason), or None to preserve prediction.

    Only override SPECIFIC_TASK.  Scope guard has precedence for unsupported
    research tasks.  The rules are intentionally abstaining in mixed/ambiguous
    contexts; it is safer to ask than silently discard a specified task.
    """
    if current_type != 'SPECIFIC_TASK' or unsupported_tasks:
        return None
    t = _n(text)
    specific = _m(t, SPECIFIC_OPERATION)
    unsure = _m(t, UNCLEAR_GOAL)

    if _m(t, PERSONAL_ACTIVITY) and not specific:
        return ('OUT_OF_SCOPE', '생물정보학 분석이 아닌 일상·행사 관련 요청을 확인했습니다.')

    # An explicit lack of research goal overrides mere alternative mentions.
    if unsure and not _m(t, TASK_PARAMETER_UNDECIDED):
        return ('NEEDS_CLARIFICATION', '보유한 자료는 언급했지만 수행할 분석 목표나 작업을 정하지 않았습니다.')

    # Protect named operations and concrete analysis tasks from broad-goal cues.
    if _m(t, BROAD_GOAL) and not specific:
        return ('BROAD_GOAL', '구체적인 분석 작업이 아니라 연구 주제·방향·큰 흐름을 요청했습니다.')

    return None
