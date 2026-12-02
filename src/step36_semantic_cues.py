"""STEP 36: task-grounded language cues, developed AFTER STEP35 holdout inspection.

IMPORTANT: STEP35 is no longer a blind test set for this revision. This
module is for development / regression only, not independent generalization.
Does NOT validate biological files, species compatibility, or tool outcomes.
"""
from __future__ import annotations
import re
import unicodedata


def match(text: str, pattern: str) -> bool:
    return re.search(pattern, unicodedata.normalize('NFKC', text), flags=re.I) is not None


# Strong, action-bearing cues only; domain terms by themselves are insufficient.
TASK_CUES = {
    'DEG': (
        r'(?:변동|유의|차등\s*발현)\s*(?:된\s*)?(?:유전자|전사체).{0,32}(?:검정|선별|찾|추출|골라|고르|검출)|'
        r'(?:변동|유의|차등\s*발현)\s*(?:유전자|전사체).{0,32}(?:검정|찾|선별|골라|고르)|'
        r'(?:발현\s*비교|발현\s*차이|발현\s*변화).{0,46}(?:유의|변동).{0,18}(?:유전자|전사체)|'
        r'(?:raw\s*(?:read\s*)?count|원시\s*카운트|비정규화\s*카운트).{0,135}'
        r'(?:조건\s*사이|전후|처리군|대조군).{0,45}(?:차이|유의|달라).{0,24}(?:전사체|유전자)|'
        r'(?:조건|처리군|대조군).{0,100}(?:raw\s*(?:read\s*)?count).{0,100}'
        r'(?:차이|유의).{0,20}(?:전사체|유전자)|'
        r'(?:raw\s*(?:read\s*)?count|원시\s*카운트).{0,110}(?:차이|유의).{0,30}(?:전사체|유전자).{0,32}(?:찾|골라|고르|선별|추출)'
    ),
    'COEXPRESSION': (
        r'공변동\s*유전자.{0,35}(?:모듈|나누|그룹|집단)|'
        r'(?:발현\s*)?공분산.{0,70}(?:모듈|대표\s*유전자|군집)|'
        r'(?:발현\s*행렬|발현행렬|발현\s*매트릭스).{0,95}'
        r'(?:상관|함께\s*움직|군집|모듈).{0,45}(?:묶|만들|찾|추출|연결)|'
        r'(?:상관\s*보이는|서로\s*높은\s*상관).{0,42}유전자\s*(?:군집|집단|모듈)'
    ),
    'COMPOUND_TARGET': (
        r'(?:유도체|후보\s*분자|분자\s*구조|구조식|화합물|저분자|소분자|리간드|SMILES)'
        r'.{0,100}(?:잠재적|약리|예측|미지의|어떤).{0,32}(?:표적|타겟|단백질)|'
        r'(?:유도체|후보\s*분자|구조식|화합물|저분자|SMILES)'
        r'.{0,100}(?:표적|타겟).{0,45}(?:예측|찾|좁히|추정|발굴)|'
        r'(?:예측|잠재적)\s*(?:약리\s*)?(?:표적|타겟).{0,45}(?:찾|예측|좁히|추정)|'
        r'(?:어떤\s*단백질).{0,34}(?:표적|타겟).{0,40}(?:계산|후보|좁히|예측)'
    ),
    'PPI': (
        r'(?:유전자\s*산물|단백질\s*산물).{0,35}(?:상호\s*작용|연결망|네트워크)|'
        r'(?:상호\s*작용|단백질\s*연관).{0,25}(?:연결망|그래프).{0,25}(?:확인|그리|분석|만들|추출)'
    ),
    'ENRICHMENT': (
        r'(?<![A-Za-z])GO(?![A-Za-z]).{0,42}(?:biological\s*process|기능|항목).{0,40}(?:편중|유의|과대표집)|'
        r'(?:경로|기능|유전자\s*집합).{0,35}(?:수준|기반|단위).{0,24}(?:enrichment|풍부도|편중)|'
        r'(?:enrichment|풍부도).{0,40}(?:결과|분석|검사|계산|보고\s*싶)|'
        r'(?:유전자|전사체).{0,90}(?:GO\s*biological\s*process).{0,25}(?:편중|검사)'
    ),
    'MD': (
        r'(?<![A-Za-z])(?:RMSD|RMSF)(?![A-Za-z]).{0,55}(?:계산|분석|산출|구하|측정|확인)|'
        r'(?:계산|분석|산출|구하|측정).{0,50}(?<![A-Za-z])(?:RMSD|RMSF)(?![A-Za-z])'
    ),
}


def new_intent_cues(text: str, blocked: set[str]) -> set[str]:
    # This function never promotes non-specific requests to specific.
    return {label for label, pat in TASK_CUES.items()
            if label not in blocked and match(text, pat)}


def has_new_deg_request(text: str) -> bool:
    return match(text, TASK_CUES['DEG']) or match(text,
        r'차등\s*발현\s*(?:분석|검정)|\bDEG\b.{0,18}(?:찾|검정|분석)|'
        r'(?:처리군|대조군|실험군).{0,65}발현.{0,18}(?:비교|차이)')


def compound_mode(text: str) -> str | None:
    """Predict only for explicit *prediction* cues; do not infer availability."""
    predictive = match(text,
        r'(?:잠재적|예측|미지의|가능한).{0,30}(?:약리\s*)?(?:표적|타겟|단백질)|'
        r'(?:표적|타겟).{0,50}(?:예측|계산으로\s*후보|후보\s*좁히|좁혀)|'
        r'(?:어떤\s*단백질).{0,55}(?:표적|타겟).{0,55}(?:계산|좁혀|후보)')
    lookup = match(text,
        r'\bChEMBL\b.{0,40}(?:조회|검색|확인)|'
        r'(?:알려진|기존|문헌|실험).{0,30}(?:표적|활성값).{0,30}(?:조회|검색|확인)')
    if predictive and lookup:
        return 'both'
    if predictive:
        return 'predict'
    if lookup:
        return 'existing'
    return None


def completed_string_network(text: str) -> bool:
    """Require PAST evidence of a stored STRING graph, not future construction."""
    return match(text,
        r'(?:이미|기존|보유).{0,65}(?<![A-Za-z])STRING(?![A-Za-z]).{0,80}'
        r'(?:상호\s*작용\s*)?(?:그래프|네트워크|결과|network|graph).{0,35}'
        r'(?:있(?:습니|어요|다)|얻(?:었|은)|저장(?:한|된|했)|확보(?:한|했)|'
        r'만들(?:었|어\s*둔)|구축(?:했|한)|완성(?:된|했))|'
        r'(?<![A-Za-z])STRING(?![A-Za-z]).{0,65}'
        r'(?:상호\s*작용\s*)?(?:그래프|네트워크|결과|graph).{0,45}'
        r'(?:이미|기존|보유|얻었|저장했|있어요|있습니다|구축했|완료했|만들었)')


def existing_md_trajectory(text: str) -> bool:
    """An existing trajectory for analysis, not a promised new simulation."""
    if not match(text, r'(?<![A-Za-z])(?:XTC|DCD|TRR)(?![A-Za-z])|궤적|trajectory'):
        return False
    if not match(text, r'(?<![A-Za-z])(?:RMSD|RMSF)(?![A-Za-z])|궤적.{0,30}(?:분석|계산)'):
        return False
    if match(text, r'(?:궤적|XTC|DCD|TRR).{0,26}(?:없|미보유|아직\s*못)'):
        return False
    return match(text,
        r'(?:생성한|만든|저장된|보유한|확보한|기존|가지고\s*있는).{0,80}'
        r'(?<![A-Za-z])(?:XTC|DCD|TRR)(?![A-Za-z])|'
        r'(?<![A-Za-z])(?:XTC|DCD|TRR)(?![A-Za-z]).{0,95}'
        r'(?:있|보유|저장|생성했|만들었|확보|파일로)|'
        r'(?:연구실|GROMACS).{0,40}(?:생성한|만든).{0,28}(?:XTC|DCD|TRR)')
