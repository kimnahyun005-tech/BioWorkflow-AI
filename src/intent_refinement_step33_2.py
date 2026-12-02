"""BioWorkflow AI STEP 33-2: conservative workflow-intent postprocessing.

Apply AFTER intent_rules.refine_intents and scope_guard.apply_scope_guard.

This module adds generalizable request-cue checks and context-specific suppression,
without changing trained models or the tool catalog. Cases already examined in
regression testing must not be presented as new independent test accuracy.
"""
from __future__ import annotations

import re
import unicodedata
from step36_semantic_cues import (new_intent_cues, has_new_deg_request,
    compound_mode, completed_string_network, existing_md_trajectory)
from step37_request_type import decide_request_type
from step38_context_hints import infer_step38_context


def _has(text: str, pattern: str) -> bool:
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or ""))


# Patterns require *task intent*, not a scientific word by itself.
DISEASE_GENE_TASK = (
    r"(?<![A-Za-z])GeneCards(?![A-Za-z])|"
    r"(?:질병|질환|암|종양|섬유화|백혈병|당뇨병|알츠하이머|파킨슨)"
    r".{0,45}(?:관련|연관|연결|후보|발굴).{0,25}유전자|"
    r"유전자.{0,24}(?:질병|질환|암).{0,24}(?:연관|관련|검색|조회)"
)

COMPOUND_DOMAIN = r"(?:화합물|소분자|저분자|약물|리간드|천연물|식물\s*유래|SMILES|SDF|분자\s*구조|후보\s*물질)"
TARGET_NOUN = r"(?:표적|타겟|단백질\s*표적|target)"
TARGET_PRED_ACTION = r"(?:찾|예측|추정|탐색|알아|발굴|추천|추려|선별|모르|없)"
COMPOUND_TARGET_TASK = (
    rf"{COMPOUND_DOMAIN}.{{0,115}}{TARGET_NOUN}.{{0,50}}{TARGET_PRED_ACTION}|"
    rf"{COMPOUND_DOMAIN}.{{0,90}}(?:잠재적|가능한|후보).{{0,24}}(?:단백질|표적|타겟)|"
    rf"{TARGET_NOUN}.{{0,45}}{TARGET_PRED_ACTION}.{{0,95}}{COMPOUND_DOMAIN}|"
    rf"(?:SwissTargetPrediction|ChEMBL)"
)

PPI_TASK = (
    r"(?:단백질|유전자).{0,60}(?:연결\s*엣지|상호\s*작용\s*엣지|"
    r"상호\s*작용\s*점수|근거\s*점수|연관\s*네트워크)|"
    r"(?:연결\s*엣지|상호\s*작용\s*점수).{0,45}(?:단백질|유전자)|"
    r"(?<![A-Za-z])STRING(?![A-Za-z]).{0,45}(?:네트워크|상호작용|허브|중심성)"
)

ENRICHMENT_TASK = (
    r"(?<![A-Za-z])(?:pathway|functional|gene\s*set)\s*enrichment(?![A-Za-z])|"
    r"(?<![A-Za-z])(?:GO|KEGG)(?![A-Za-z]).{0,30}(?:pathway\s*)?enrichment(?![A-Za-z])|"
    r"(?:경로|기능|유전자\s*집합).{0,12}(?:풍부도|과대표집)|"
    r"\b(?:g:Profiler|gProfiler)\b"
)

COEX_TASK = r"공동\s*발현|공발현|\bWGCNA\b|발현\s*(?:모듈|네트워크|상관|패턴)"
# An explicit differential-expression ACTION, not merely an existing DEG list.
DEG_REQUEST = (
    r"차등\s*발현\s*(?:분석|검정|유전자\s*(?:찾|선별|검출|발굴))|"
    r"(?<![A-Za-z])DEG(?![A-Za-z]).{0,18}(?:찾|선별|검정|추출|검출|발굴|분석)|"
    r"(?:실험군|처리군|환자군|정상군|대조군|암\s*조직).{0,65}"
    r"(?:발현.{0,12}(?:차이|변화|다르)|발현이\s*달라)|"
    r"발현.{0,24}(?:차이|다르|변화).{0,15}(?:유전자|분석|검정)"
)

VIS_TASK = (
    r"\b(?:PyMOL|py3Dmol)\b|"
    r"시각화|렌더링|그림\s*(?:저장|생성|만들)|"
    r"(?:색상|색깔|컬러).{0,35}(?:표시|강조|구분)|"
    r"(?:회전|돌려).{0,18}(?:보|확인)|"
    r"(?:3D|3차원|입체)\s*구조.{0,25}(?:확인|보기|보|표시|그리)|"
    r"(?:구조|잔기|리간드).{0,28}(?:색으로|색상으로|강조|표시|보여|그림|확인)"
)

DOCKING_REQUEST = (
    r"도킹|\bdocking\b|\bAutoDock\b|\bVina\b|"
    r"(?:결합\s*(?:포즈|자세|배치)|binding\s*pose).{0,32}"
    r"(?:예측|계산|탐색|평가|구하)|"
    r"(?:예측|계산|탐색|평가).{0,25}(?:결합\s*(?:포즈|자세)|binding\s*pose)"
)

NO_CLEAR_GOAL = (
    r"(?:목표|목적).{0,25}(?:아직\s*)?(?:정하지\s*못|정하지\s*않|미정|없|모르)|"
    r"(?:어떤\s*분석|분석\s*(?:프로그램|도구|방법)).{0,30}(?:모르겠|모르겠습|정하지\s*못)"
)

# Explicitly completed STRING-network construction; not 'I want to build it'.
EXISTING_STRING_NETWORK = (
    r"(?:이미|기존|완성된|완료한|만들어\s*둔).{0,75}"
    r"(?<![A-Za-z])STRING(?![A-Za-z]).{0,70}(?:네트워크|파일|결과)|"
    r"(?<![A-Za-z])STRING(?![A-Za-z]).{0,90}(?:네트워크|파일|결과).{0,40}"
    r"(?:이미\s*(?:만들|구축|생성|완료)|만들어\s*두|완료했|끝냈|만들었|구축했)|"
    r"(?<![A-Za-z])STRING(?![A-Za-z]).{0,90}(?:이미\s*(?:만들|구축|완료)|만들어\s*둔)"
)

TRAJECTORY_INPUT = r"(?:trajectory|(?<![A-Za-z])DCD(?![A-Za-z])|(?<![A-Za-z])XTC(?![A-Za-z])|(?<![A-Za-z])TRR(?![A-Za-z])|궤적)"
TRAJECTORY_ANALYSIS = r"(?<![A-Za-z])RMSD(?![A-Za-z])|(?<![A-Za-z])RMSF(?![A-Za-z])|궤적.{0,16}(?:분석|계산|평가)"
NEW_SIM_REQUEST = r"(?:새로|새로운|처음부터).{0,25}(?:MD|시뮬레이션)|(?:MD|시뮬레이션).{0,25}(?:새로|새로운|다시\s*(?:실행|돌리|수행))"


def _requesting_new_task(text: str) -> bool:
    """Avoid emitting workflow when the user explicitly has no research goal."""
    return bool(_has(text, NO_CLEAR_GOAL))


def _has_existing_trajectory(text: str) -> bool:
    if not (_has(text, TRAJECTORY_INPUT) and _has(text, TRAJECTORY_ANALYSIS)):
        return False
    # Positive possession, not merely 'we need a trajectory'.
    possession = _has(
        text,
        r"(?:trajectory|(?<![A-Za-z])DCD(?![A-Za-z])|(?<![A-Za-z])XTC(?![A-Za-z])|(?<![A-Za-z])TRR(?![A-Za-z])|궤적).{0,75}"
        r"(?:있|보유|저장|가지고|갖고|생성해\s*둔|확보)|"
        r"(?:저장된|보유한|가지고\s*있는|만들어\s*둔).{0,65}"
        r"(?:trajectory|(?<![A-Za-z])DCD(?![A-Za-z])|(?<![A-Za-z])XTC(?![A-Za-z])|(?<![A-Za-z])TRR(?![A-Za-z])|궤적)"
    )
    missing = _has(text, r"(?:궤적|trajectory|(?<![A-Za-z])DCD(?![A-Za-z])).{0,22}(?:없|미보유|필요|아직\s*못)")
    return bool(possession and not missing and not _has(text, NEW_SIM_REQUEST))


def _has_completed_network(text: str) -> bool:
    return bool(_has(text, EXISTING_STRING_NETWORK))


def _visual_preference(text: str) -> str | None:
    """Return the precise viewer preference; only if unambiguous."""
    py3 = _has(text, r"(?<![A-Za-z])py3Dmol(?![A-Za-z])")
    pymol = _has(text, r"(?<![A-Za-z])PyMOL(?![A-Za-z])")
    # py3Dmol does not contain PyMOL, but keep explicit guard.
    if py3 and pymol:
        return None
    if py3:
        return "py3dmol"
    if pymol:
        return "pymol"
    if _has(text, r"(?:웹\s*브라우저|브라우저|browser|웹\s*페이지).{0,70}(?:시각화|회전|잔기|보|구조)|(?:시각화|회전).{0,70}(?:웹\s*브라우저|브라우저|browser)"):
        return "py3dmol"
    return None



# STEP 33-3. Initial conditions are inferred only when the action in the
# user's own sentence is clear. A mention of a resource does NOT prove that
# it exists, and an intended future gene list does NOT mean it is already held.
def infer_explicit_workflow_context(text: str, active_labels) -> dict:
    sentence = _norm(text)
    labels = set(active_labels)
    hints = {}

    if "COMPOUND_TARGET" in labels:
        lookup = _has(sentence,
            r"(?<![A-Za-z])ChEMBL(?![A-Za-z]).{0,75}(?:조회|검색|확인|활성|기존|찾)|"
            r"(?:기존|알려진|문헌|실험).{0,38}(?:표적|타겟|활성값|활성\s*정보).{0,26}(?:조회|검색|확인|찾)|"
            r"(?:표적|활성값).{0,24}(?:기존|문헌|조회)")
        predict = _has(sentence,
            r"(?:잠재적|새로운|미지의|가능한).{0,35}(?:표적|타겟|단백질)|"
            r"(?:표적|타겟).{0,35}(?:예측|추정|발굴)|"
            r"(?:표적|타겟).{0,20}(?:알아|찾아|몰라)|"
            r"(?:SwissTargetPrediction)")
        if lookup and predict:
            hints["target_mode_hint"] = "both"
        elif lookup:
            hints["target_mode_hint"] = "existing"
        elif predict:
            hints["target_mode_hint"] = "predict"

    if "PPI" in labels:
        hub = _has(sentence,
            r"(?:허브|hub|중심성|centrality|핵심\s*(?:단백질|유전자))"
            r".{0,55}(?:찾|고르|골라|고른|선정|계산|분석|추출|선별|뽑|구하|도출)|"
            r"(?:찾|고르|골라|고른|선정|계산|분석|추출|선별|뽑|구하|도출).{0,45}"
            r"(?:허브|hub|중심성|centrality|핵심\s*(?:단백질|유전자))")
        visual = _has(sentence,
            r"(?:네트워크|상호\s*작용).{0,40}(?:시각화|그리|그림|보기|보여)|"
            r"(?:시각화|그리).{0,45}(?:네트워크|상호\s*작용)")
        only_edges = _has(sentence,
            r"(?:연관\s*관계|연결\s*엣지|상호\s*작용\s*점수|근거\s*점수)\s*만\s*(?:확인|보고|조회)|"
            r"(?:연결\s*엣지|엣지|점수)\s*만\s*(?:필요|보|확인)")
        if hub:
            hints["ppi_scope_hint"] = "hub"
        elif visual:
            hints["ppi_scope_hint"] = "visual"
        elif only_edges:
            hints["ppi_scope_hint"] = "edges"

    if "MD" in labels:
        # The metric controls the follow-up question. RMSF does not imply
        # an RMSD reference structure is required.
        has_rmsd = _has(sentence, r"(?<![A-Za-z])RMSD(?![A-Za-z])")
        has_rmsf = _has(sentence, r"(?<![A-Za-z])RMSF(?![A-Za-z])")
        if has_rmsd and has_rmsf:
            hints["md_metric_hint"] = "both"
        elif has_rmsd:
            hints["md_metric_hint"] = "rmsd"
        elif has_rmsf:
            hints["md_metric_hint"] = "rmsf"

        # Distinguish a future simulation from a *completed* simulation.
        completed_sim = _has(sentence,
            r"(?:시뮬레이션|분자\s*동역학|MD).{0,30}(?:끝났|끝냈|완료했|마쳤)|"
            r"(?:이미|기존).{0,25}(?:시뮬레이션|MD).{0,25}(?:완료|끝났|마쳤)")
        new_sim = _has(sentence,
            r"(?:새로|새로운|신규|다시).{0,38}(?:MD|molecular\s+dynamics|분자\s*동역학|시뮬레이션)|"
            r"(?:MD|molecular\s+dynamics|분자\s*동역학|시뮬레이션).{0,35}"
            r"(?:새로|새롭게|돌리|진행|실행|수행|계획|예정|하려|하려고|하고자|시작|할\s*것)")
        trajectory_analysis = _has(sentence,
            r"(?:RMSD|RMSF|궤적|trajectory).{0,40}(?:분석|계산|평가|확인|구하|측정)|"
            r"(?:분석|계산|평가|구하).{0,40}(?:RMSD|RMSF|궤적|trajectory)")
        # A subsequent trajectory analysis after running NEW MD -> both.
        if not completed_sim and new_sim and trajectory_analysis:
            hints["md_mode_hint"] = "both"
        elif not completed_sim and new_sim:
            hints["md_mode_hint"] = "simulate"
        elif trajectory_analysis and not new_sim:
            hints["md_mode_hint"] = "analyze"

    # Input source dependency: the user's just-found disease-related gene set
    # must feed downstream enrichment. Does not apply to unrelated gene lists.
    if "DISEASE_GENE" in labels and "ENRICHMENT" in labels:
        ordered_gene_task = _has(sentence,
            r"(?:질환|질병|암|종양).{0,75}(?:유전자|gene).{0,115}"
            r"(?:그|이|해당|앞서|위|추출한|찾은|선정한|얻은).{0,35}"
            r"(?:유전자|gene|목록|집합|리스트).{0,65}"
            r"(?:enrichment|풍부도|과대표집)|"
            r"(?:GeneCards|질환|질병).{0,75}(?:유전자|gene).{0,100}"
            r"(?:그\s*유전자|해당\s*유전자).{0,70}(?:enrichment|풍부도)")
        unrelated = _has(sentence,
            r"(?:별도|다른|무관한|독립적인).{0,30}"
            r"(?:유전자\s*목록|유전자\s*집합|데이터).{0,50}(?:enrichment|풍부도)")
        if ordered_gene_task and not unrelated:
            hints["enrichment_input_source"] = "DISEASE_GENE"

    return hints

def refine_workflow_intents(text: str, prediction: dict) -> dict:
    """Refine already predicted (possibly scope-guarded) request, conservatively.

    Never change a known OUT_OF_SCOPE, BROAD_GOAL or NEEDS_CLARIFICATION into
    SPECIFIC_TASK; a clear unsupported request should never be resurrected.
    """
    result = dict(prediction)
    labels = list(dict.fromkeys(result.get("intent_labels", [])))
    result["intent_labels"] = labels
    result.setdefault("workflow_context", {})
    context = dict(result["workflow_context"])
    context["view_tool_preference"] = _visual_preference(_norm(text))
    result["workflow_context"] = context
    result.setdefault("available_inputs", [])
    available = list(dict.fromkeys(result["available_inputs"]))

    # STEP34-3: 연구 기획/기전 이해라는 상위 목표가 명시됐고
    # 실제 분석 작업이 지정되지 않은 경우, 모델이 작업이나 미지원으로
    # 분류했더라도 'BROAD_GOAL'로 보수적으로 보정합니다.
    # ATAC-seq 등 명시적 미지원 작업은 기존 OUT_OF_SCOPE 결과를 유지합니다.
    broad_goal_cue = (
        r"(?:연구|프로젝트|과제).{0,45}(?:기획|구상|방향을\s*정|설계)|"
        r"(?:기획|구상).{0,35}(?:연구|프로젝트|과제)|"
        r"(?:기전|메커니즘|작동\s*원리).{0,70}(?:이해|규명|밝히|알아보)"
    )
    explicit_operation = (
        r"(?:DEG|WGCNA|GeneCards|ChEMBL|SwissTargetPrediction|"
        r"STRING|g:Profiler|AutoDock|Vina|PyMOL|py3Dmol|OpenMM|MDAnalysis|"
        r"RMSD|RMSF|도킹|차등\s*발현|공동\s*발현|공발현|"
        r"풍부도|과대표집|enrichment|발현\s*행렬|"
        r"엣지\s*(?:추출|생성)|구조\s*시각화|"
        r"유전자\s*(?:목록|리스트).{0,20}(?:추출|생성|찾|선별))"
    )
    sentence = _norm(text)
    # STEP37: mutually exclusive request-type correction before intent expansion.
    # Already recognized out-of-scope research tasks retain scope_guard priority.
    correction = decide_request_type(
        sentence, result.get("request_type"), result.get("unsupported_tasks", []))
    if correction is not None:
        corrected_type, reason = correction
        result["request_type"] = corrected_type
        result["intent_labels"] = []
        result["rule_added"] = []
        result["rule_removed"] = labels
        result["needs_clarification"] = False
        context["type_override_reason"] = reason
        return result
    if (not result.get("unsupported_tasks")
            and _has(sentence, broad_goal_cue)
            and not _has(sentence, explicit_operation)):
        result["request_type"] = "BROAD_GOAL"
        result["intent_labels"] = []
        result["rule_added"] = []
        result["rule_removed"] = labels
        result["needs_clarification"] = False
        context["type_override_reason"] = (
            "구체적인 도구·분석 작업 없이 연구 기획 또는 기전 이해라는 목표를 제시했습니다."
        )
        return result

    if result.get("request_type") != "SPECIFIC_TASK":
        return result

    if _requesting_new_task(sentence) and not any(_has(sentence, cue) for cue in
        (DEG_REQUEST, COEX_TASK, DISEASE_GENE_TASK, COMPOUND_TARGET_TASK,
         PPI_TASK, ENRICHMENT_TASK, VIS_TASK, DOCKING_REQUEST, TRAJECTORY_ANALYSIS)):
        result["request_type"] = "NEEDS_CLARIFICATION"
        result["intent_labels"] = []
        result["needs_clarification"] = False
        result["workflow_context"]["type_override_reason"] = "명시적인 분석 목적이 정해지지 않았습니다."
        result["rule_added"] = []
        result["rule_removed"] = labels
        return result

    original = list(labels)
    labels_set = set(labels)
    blocked = set(result.get("excluded_intents", [])) | set(result.get("completed_intents", []))
    active = set()
    for label, pattern in (
        ("DISEASE_GENE", DISEASE_GENE_TASK),
        ("COMPOUND_TARGET", COMPOUND_TARGET_TASK),
        ("PPI", PPI_TASK),
        ("ENRICHMENT", ENRICHMENT_TASK),
    ):
        if label not in blocked and _has(sentence, pattern):
            active.add(label)
    active.update(new_intent_cues(sentence, blocked))
    labels_set.update(active)

    if "COMPOUND_TARGET" in labels_set:
        mode = compound_mode(sentence)
        if mode:
            context["target_mode_hint"] = mode

    # A clearly stated predictive compound-target task can prefill the web
    # decision 'predict'; this does not imply that any target is validated.
    if "COMPOUND_TARGET" in labels_set and _has(sentence, COMPOUND_DOMAIN):
        if _has(sentence, r"(?:표적|타겟).{0,28}(?:예측|추정|찾아|발굴)|(?:잠재적|가능한).{0,35}(?:표적|타겟|단백질)"):
            if not _has(sentence, r"(?:기존|알려진|문헌).{0,25}(?:조회|검색|정보|확인)"):
                context["target_mode_hint"] = "predict"

    if "COMPOUND_TARGET" in labels_set and compound_mode(sentence):
        context["target_mode_hint"] = compound_mode(sentence)

    # Coexpression with a *previous* DEG list does not demand a new DEG analysis.
    if (
        "DEG" in labels_set and "COEXPRESSION" in labels_set
        and (_has(sentence, COEX_TASK) or "COEXPRESSION" in active) and not (
            _has(sentence, DEG_REQUEST) or has_new_deg_request(sentence))
    ):
        labels_set.discard("DEG")

    # A molecule's structure in a docking request is input data, not a separate
    # request to render it; likewise, 'binding ligand' in a PDB viewer prompt
    # is not by itself a docking request.
    if "STRUCTURE_VIS" in labels_set and "DOCKING" in labels_set:
        wants_vis = _has(sentence, VIS_TASK)
        wants_docking = _has(sentence, DOCKING_REQUEST)
        if wants_docking and not wants_vis:
            labels_set.discard("STRUCTURE_VIS")
        elif wants_vis and not wants_docking:
            labels_set.discard("DOCKING")

    # For work already done, retain PPI objective but exclude only STRING step.
    if "PPI" in labels_set and (_has_completed_network(sentence) or completed_string_network(sentence)):
        subs = list(dict.fromkeys(result.get("completed_subtasks", [])))
        if "PPI_NETWORK" not in subs:
            subs.append("PPI_NETWORK")
        result["completed_subtasks"] = subs
        if _has(sentence, r"중심성|허브|\bhub\b|핵심\s*단백질"):
            context["ppi_scope_hint"] = "hub"

    if "MD" in labels_set and (_has_existing_trajectory(sentence) or existing_md_trajectory(sentence)):
        if "MD_TRAJECTORY" not in available:
            available.append("MD_TRAJECTORY")
        context["md_mode_hint"] = "analyze"
    result["available_inputs"] = available

    score_order = list(result.get("intent_scores", {}))
    all_order = score_order + [lab for lab in labels_set if lab not in score_order]
    result["intent_labels"] = [lab for lab in all_order if lab in labels_set]
    pre_added = set(result.get("rule_added", []))
    result["rule_added"] = [lab for lab in all_order if lab in (pre_added | (labels_set - set(original))) and lab in labels_set]
    result["rule_removed"] = [lab for lab in original if lab not in labels_set]
    # Concrete task/mode hints are separate from the intent labels. They are
    # used only as initial UI defaults, not proof of data availability.
    inferred = infer_explicit_workflow_context(sentence, result["intent_labels"])
    context.update(inferred)
    # STEP38: only supplement missing action-mode UI defaults.
    # Does not change intent labels or assert that input files are valid.
    context.update(infer_step38_context(sentence, result["intent_labels"], context))
    if "COMPOUND_TARGET" in result["intent_labels"] and compound_mode(sentence):
        context["target_mode_hint"] = compound_mode(sentence)
    # Explicit semantic hints override earlier coarse target/MD hints.
    result["workflow_context"] = context
    result["needs_clarification"] = not bool(labels_set)
    return result
