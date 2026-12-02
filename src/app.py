"""BioWorkflow AI: 대화형 후속 질문 및 조건부 워크플로.

설치 위치: <프로젝트>/src/app.py
기존 workflow_engine.py, intent_rules.py, scope_guard.py, configs/tool_catalog.json 사용.
STEP 32: CLI와 동일한 지원 범위 검사 및 완료된 MD 단계 필터 적용.
"""
from pathlib import Path
import re
import sys
import unicodedata

import streamlit as st

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from workflow_engine import (
    load_resources, predict_request, order_intents, select_workflow_steps,
    get_workflow_connections
)
from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents


st.set_page_config(page_title="BioWorkflow AI", page_icon="🧬", layout="wide")


# 각 질문은 하나의 명확한 상태값에만 대응한다.
# value -> 사용자 표시 문구
QUESTIONS = {
    "target_mode": {
        "prompt": "화합물 표적을 어떤 방식으로 탐색하시겠습니까?",
        "options": {
            "existing": "기존 실험·문헌 정보 조회",
            "predict": "새로운 표적 후보 예측",
            "both": "기존 정보 조회와 후보 예측 모두",
            "unsure": "잘 모르겠습니다",
        },
    },
    "ligand_input": {
        "prompt": "보유하고 계신 화합물 구조 정보의 형식을 선택해 주십시오.",
        "options": {
            "smiles": "SMILES 형식으로 보유하고 있습니다",
            "sdf_mol": "SDF/MOL 파일을 보유하고 있습니다",
            "ready_3d": "준비된 3D 리간드 구조를 보유하고 있습니다",
            "none": "화합물 구조가 없습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "ligand_3d": {
        "prompt": "해당 SDF/MOL 파일에 3D 원자 좌표가 포함되어 있습니까?",
        "options": {
            "yes": "예, 3D 좌표가 포함되어 있습니다",
            "no": "아니요, 2D 구조만 포함되어 있습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "protein_state": {
        "prompt": "도킹 대상 표적 단백질은 어느 단계까지 준비되어 있습니까?",
        "options": {
            "no_target": "아직 표적 단백질을 선정하지 않았습니다",
            "id_only": "표적은 선정했으나 3D 구조는 없습니다",
            "structure": "표적 단백질의 3D 구조를 보유하고 있습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "target_structure_match": {
        "prompt": (
            "표적 후보를 선정하셨습니까? 선정하셨다면 보유한 단백질 3D 구조가 "
            "해당 후보와 일치하는지 확인하셨습니까? "
            "(후보를 아직 선정하지 않았다면 해당 항목을 선택해 주십시오.)"
        ),
        "options": {
            "matched": "후보와 구조가 일치함을 확인했습니다",
            "unverified": "후보는 선정했으나 구조 일치 여부는 확인하지 않았습니다",
            "mismatch": "후보와 보유 구조가 서로 다른 표적에 해당합니다",
            "no_candidate": "아직 표적 후보를 선정하지 않았습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "binding_site": {
        "prompt": "도킹할 결합 부위 또는 탐색 박스를 설정하셨습니까?",
        "options": {
            "known": "예, 설정했습니다",
            "unknown": "아니요, 아직 설정하지 않았습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "md_mode": {
        "prompt": "분자동역학에서 수행하려는 작업을 선택해 주십시오.",
        "options": {
            "simulate": "새 MD 시뮬레이션만 수행",
            "analyze": "기존 궤적만 분석",
            "both": "새 시뮬레이션 후 궤적 분석",
            "unsure": "잘 모르겠습니다",
        },
    },
    "md_files": {
        "prompt": "기존 MD 궤적 파일과 토폴로지 파일을 보유하고 있습니까?",
        "options": {
            "both": "궤적과 토폴로지 파일을 모두 보유하고 있습니다",
            "traj_only": "궤적 파일만 보유하고 있습니다",
            "none": "두 파일 모두 없습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "md_metric": {
        "prompt": "궤적에서 어떤 지표를 분석하고자 하십니까?",
        "options": {
            "rmsd": "RMSD (구조 편차) 계산",
            "rmsf": "RMSF (원자·잔기 변동) 계산",
            "both": "RMSD와 RMSF 모두 계산",
            "other": "다른 궤적 지표를 분석",
            "unsure": "아직 정하지 않았습니다",
        },
    },
    "md_rmsf_selection": {
        "prompt": "RMSF 계산에 사용할 원자 또는 잔기 선택 기준을 정하셨습니까?",
        "options": {
            "yes": "예, 원자·잔기 선택 기준을 정했습니다",
            "no": "아니요, 아직 정하지 않았습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "md_reference": {
        "prompt": "RMSD 계산에 사용할 참조 구조와 원자 선택 기준을 정하셨습니까?",
        "options": {
            "both": "참조 구조와 원자 선택 기준을 모두 정했습니다",
            "reference_only": "참조 구조만 정했습니다",
            "atoms_only": "원자 선택 기준만 정했습니다",
            "neither": "아직 둘 다 정하지 않았습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "ppi_scope": {
        "prompt": "단백질 네트워크 분석의 범위를 선택해 주십시오.",
        "options": {
            "edges": "연관 관계만 확인",
            "visual": "네트워크 시각화까지",
            "hub": "허브·중심성 분석까지",
            "unsure": "잘 모르겠습니다",
        },
    },
    "expression": {
        "prompt": "차등발현 분석에 사용할 발현 데이터의 유형을 선택해 주십시오.",
        "options": {
            "counts": "RNA-seq 원시 count",
            "normalized": "정규화된 발현 데이터",
            "none": "아직 데이터가 없습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "coexp_data": {
        "prompt": "공동발현 분석에 필요한 샘플별 발현 행렬을 보유하고 있습니까?",
        "options": {
            "yes": "예, 샘플별 발현 행렬을 보유하고 있습니다",
            "no": "아니요, 아직 보유하고 있지 않습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "gene_list": {
        "prompt": "풍부도 분석에 사용할 유전자 목록은 어떤 상태입니까?",
        "options": {
            "yes": "이미 유전자 목록을 보유하고 있습니다",
            "upstream": "선행 분석에서 유전자 목록을 생성할 예정입니다",
            "no": "아니요, 아직 목록이 없습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
    "vis_structure": {
        "prompt": "시각화할 분자의 구조 파일을 보유하고 있습니까?",
        "options": {
            "yes": "예, 구조 파일을 보유하고 있습니다",
            "no": "아니요, 아직 보유하고 있지 않습니다",
            "unsure": "잘 모르겠습니다",
        },
    },
}


def default_state():
    if "bio_dialogue_version" not in st.session_state or st.session_state.bio_dialogue_version != 9:
        st.session_state.bio_dialogue_version = 9
        st.session_state.bio_query = ""
        st.session_state.bio_answers = {}
        st.session_state.bio_history = []
        st.session_state.bio_inferred_answers = {}


def reset_for_query(query):
    st.session_state.bio_query = query
    st.session_state.bio_answers = {}
    st.session_state.bio_history = []
    st.session_state.bio_inferred_answers = {}



def seed_answers_from_query(text, result):
    """Only prefill answers directly justified by the current request text."""
    answers = st.session_state.bio_answers
    inferred = st.session_state.bio_inferred_answers
    labels = set(result.get("intent_labels", []))
    ctx = result.get("workflow_context", {})

    # Only a clear requested operation is prefilled. It is still a user
    # statement, not evidence that the biological input files are valid.
    target_mode = ctx.get("target_mode_hint")
    if "COMPOUND_TARGET" in labels and target_mode in {"existing", "predict", "both"}:
        if "target_mode" not in answers:
            answers["target_mode"] = target_mode
            inferred["target_mode"] = (
                "최초 입력에서 화합물 표적 탐색 방식을 파악했습니다. "
                "조회·예측 결과의 정확성은 검증하지 않았습니다."
            )

    ppi_scope = ctx.get("ppi_scope_hint")
    if "PPI" in labels and ppi_scope in {"edges", "visual", "hub"}:
        if "ppi_scope" not in answers:
            answers["ppi_scope"] = ppi_scope
            inferred["ppi_scope"] = "최초 입력에서 단백질 네트워크 분석 범위를 파악했습니다."

    if ("ENRICHMENT" in labels and "DISEASE_GENE" in labels
            and ctx.get("enrichment_input_source") == "DISEASE_GENE"):
        if "gene_list" not in answers:
            answers["gene_list"] = "upstream"
            inferred["gene_list"] = (
                "원문에서 질환 관련 분석으로 유전자 목록을 정리한 후 "
                "풍부도 분석에 사용할 계획을 파악했습니다. "
                "목록 생성이나 파일 확보가 완료되었다는 뜻은 아닙니다."
            )

    md_mode = ctx.get("md_mode_hint")
    if "MD" in labels and md_mode in {"simulate", "analyze", "both"}:
        if "md_mode" not in answers:
            answers["md_mode"] = md_mode
            inferred["md_mode"] = "최초 입력에서 분자동역학 수행 방식을 파악했습니다."

    metric = ctx.get("md_metric_hint")
    if "MD" in labels and metric in {"rmsd", "rmsf", "both"}:
        if "md_metric" not in answers:
            answers["md_metric"] = metric
            inferred["md_metric"] = "최초 입력에 명시된 궤적 분석 지표를 파악했습니다."

    # STEP34-3: 최초 요청에 이미 기술된 입력을 다시 묻지 않습니다.
    # '데이터를 확보할 예정'과 '현재 보유'를 구분하며,
    # 실제 파일의 존재·내용을 검증했다는 뜻은 아닙니다.
    clauses = re.split(r"[.!?;\n]", unicodedata.normalize("NFKC", text))

    def stated_available(marker_pattern, use_pattern):
        for clause in clauses:
            if not re.search(marker_pattern, clause, flags=re.IGNORECASE):
                continue
            if re.search(
                r"(?:없(?:습니|어|다|음)|미보유|미확보|아직\s*못|"
                r"확보(?:할|해야)|준비(?:할|해야)|만들\s*예정|"
                r"생성\s*예정|아직\s*없)",
                clause, flags=re.IGNORECASE,
            ):
                continue
            if re.search(use_pattern, clause, flags=re.IGNORECASE):
                return True
        return False

    if "DEG" in labels and "expression" not in answers:
        raw_counts = (
            r"(?:RNA[\s-]*seq.{0,35})?"
            r"(?:원시|raw|비정규화)\s*(?:read\s*)?(?:카운트|count(?:s)?)"
        )
        if stated_available(
            raw_counts,
            r"(?:카운트|counts?)(?:\s*(?:표|행렬|데이터))?(?:가|이|는|를)?\s*.{0,12}"
            r"(?:있|보유|가지고|갖고|확보했|준비했|받았|사용|제공)",
        ):
            answers["expression"] = "counts"
            inferred["expression"] = (
                "최초 입력에서 RNA-seq 원시 카운트를 보유한다고 설명했습니다. "
                "실제 count 행렬과 실험 설계는 별도 검증이 필요합니다."
            )

    if "COEXPRESSION" in labels and "coexp_data" not in answers:
        if stated_available(
            r"(?:샘플별|샘플\s*단위|표본별).{0,20}(?:발현\s*(?:행렬|매트릭스|데이터))|"
            r"(?:발현\s*(?:행렬|매트릭스|matrix)|expression\s*matrix)",
            r"(?:에서|으로|사용(?:해|하|할)|보유|있|가지고|갖고|확보했|준비했|측정했)",
        ):
            answers["coexp_data"] = "yes"
            inferred["coexp_data"] = (
                "최초 입력에서 샘플별 발현 행렬의 사용·보유를 언급했습니다. "
                "행렬의 품질 및 샘플 수는 검증되지 않았습니다."
            )

    if "ENRICHMENT" in labels and "gene_list" not in answers:
        already_selected = (
            r"(?:선별|추출|정리|확보|수집|선정)(?:해)?\s*(?:둔|놓은|놓았|두었|한|해\s*둔)|"
            r"(?:이미|기존|보유한|가지고\s*있는).{0,28}"
        )
        if stated_available(
            r"(?:유전자\s*(?:목록|리스트|집합)|\d+\s*개\s*(?:의\s*)?유전자)",
            already_selected,
        ):
            answers["gene_list"] = "yes"
            inferred["gene_list"] = (
                "최초 입력에서 선별·확보된 유전자 목록을 언급했습니다. "
                "유전자 ID 및 종·배경집합의 적합성은 별도 확인이 필요합니다."
            )

    existing_md = (
        "MD_SIMULATION" in result.get("completed_subtasks", [])
        or "MD_TRAJECTORY" in result.get("available_inputs", [])
    )
    if "MD" not in labels or not existing_md:
        return

    if "md_mode" not in answers:
        answers["md_mode"] = "analyze"
        inferred["md_mode"] = (
            "원문에서 기존 MD 궤적을 이용한 분석 요청을 확인했습니다."
        )

    normalized = unicodedata.normalize("NFKC", text).lower()
    has_trajectory = bool(re.search(r"trajectory|궤적|\bdcd\b|\bxtc\b|\btrr\b", normalized))
    has_topology = bool(re.search(r"topology|토폴로지|\bgro\b|\bpsf\b|\bprmtop\b", normalized))
    possession = bool(re.search(
        r"저장된|생성한|만든|보유(?:한|하고|중|중인)?|가지고|갖고|파일로|파일을 사용|파일이\s*있|파일을\s*확보|토폴로지(?:가|는)?\s*있",
        normalized,
    ))
    absence = bool(re.search(
        r"(?:없|미보유|미확보|찾지 못|아직 못|부족)", normalized
    ))
    if has_trajectory and has_topology and possession and not absence:
        if "md_files" not in answers:
            answers["md_files"] = "both"
            inferred["md_files"] = (
                "원문에서 궤적과 토폴로지의 보유를 언급했습니다. "
                "실제 파일은 검증하지 않았습니다."
            )


@st.cache_resource
def get_resources():
    return load_resources()


def show_items(label, items):
    if items:
        st.markdown(f"**{label}**")
        for item in items:
            st.markdown(f"- {item}")


def next_question(ordered, answers):
    """이미 답한 질문은 반복하지 않고, 현재 조건에 필요한 질문만 찾는다."""
    candidates = []
    if "COMPOUND_TARGET" in ordered:
        candidates.append("target_mode")
    # ChEMBL 기존 정보 조회만 원하는 경우에는 구조 형식을 강제로 묻지 않음.
    needs_ligand_structure = (
        "DOCKING" in ordered
        or (
            "COMPOUND_TARGET" in ordered
            and answers.get("target_mode") in ("predict", "both")
        )
    )
    if needs_ligand_structure:
        candidates.append("ligand_input")
        if answers.get("ligand_input") == "sdf_mol":
            candidates.append("ligand_3d")
    if "DOCKING" in ordered:
        candidates.append("protein_state")
        # 새 표적 예측을 요청했다면 '보유 구조 == 예측 표적' 확인이 선행된다.
        # 표적 후보가 확정되지 않은 상태에서는 결합 영역을 확정하지 않는다.
        if answers.get("protein_state") == "structure":
            predicts_new_target = (
                "COMPOUND_TARGET" in ordered
                and answers.get("target_mode") in {"predict", "both"}
            )
            if predicts_new_target:
                candidates.append("target_structure_match")
                if answers.get("target_structure_match") == "matched":
                    candidates.append("binding_site")
            else:
                candidates.append("binding_site")
    if "MD" in ordered:
        candidates.append("md_mode")
        if answers.get("md_mode") == "analyze":
            candidates.append("md_files")
        if answers.get("md_mode") in {"analyze", "both"}:
            candidates.append("md_metric")
            if answers.get("md_metric") in {"rmsd", "both"}:
                candidates.append("md_reference")
            if answers.get("md_metric") == "rmsf":
                candidates.append("md_rmsf_selection")
    if "PPI" in ordered:
        candidates.append("ppi_scope")
    if "DEG" in ordered:
        candidates.append("expression")
    if "COEXPRESSION" in ordered:
        candidates.append("coexp_data")
    if "ENRICHMENT" in ordered:
        candidates.append("gene_list")
    if "STRUCTURE_VIS" in ordered:
        candidates.append("vis_structure")

    for key in candidates:
        if key not in answers:
            return key
    return None


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def interpret_answer(question_key, message):
    """명시적 키워드만 매핑. 상충하거나 애매하면 None (추측 금지)."""
    if question_key is None:
        return None
    s = normalize(message)
    options = QUESTIONS[question_key]["options"]
    # 선택지 문구를 그대로 입력하는 경우
    for code, display in options.items():
        if s == normalize(display):
            return code

    if question_key == "ligand_input":
        if "sdf" in s or "mol파일" in s or "molfile" in s:
            return "sdf_mol"
        if "smiles" in s:
            return "smiles"
        if "3d" in s and ("리간드" in s or "화합물" in s) and not ("없" in s):
            return "ready_3d"
        if "구조" in s and any(x in s for x in ("없어", "없음", "못구했")):
            return "none"
    elif question_key == "ligand_3d":
        if "2d" in s or "2차원" in s or "3d없" in s:
            return "no"
        if ("3d" in s or "3차원" in s) and ("있" in s or "포함" in s):
            return "yes"
    elif question_key == "protein_state":
        if ("못찾" in s or "안찾" in s or "모르" in s) and "표적" in s:
            return "no_target"
        if ("3d" in s or "3차원" in s) and "없" in s:
            return "id_only"
        if ("3d" in s or "3차원" in s) and "있" in s:
            return "structure"
        if "표적" in s and ("정해" in s or "알고" in s) and "구조" in s and "없" in s:
            return "id_only"
    elif question_key == "target_structure_match":
        if any(x in s for x in ("후보아직", "후보를아직", "아직후보", "미선정")):
            return "no_candidate"
        if any(x in s for x in ("일치하지않", "서로다른", "다른표적", "다른단백질")):
            return "mismatch"
        if any(x in s for x in ("아직확인", "확인못", "미확인", "모르겠")):
            return "unverified"
        if any(x in s for x in ("일치함", "일치해", "동일한표적", "같은표적", "같은단백질")):
            return "matched"
    elif question_key == "target_mode":
        existing = any(x in s for x in ("기존", "알려진", "문헌", "실험정보"))
        predict = any(x in s for x in ("예측", "새표적", "새로운표적"))
        if existing and predict:
            return "both"
        if predict:
            return "predict"
        if existing:
            return "existing"
        if "둘다" in s or "모두" in s:
            return "both"
    elif question_key == "md_mode":
        simulate = any(x in s for x in ("시뮬레이션", "md돌", "새로돌"))
        analysis = any(x in s for x in ("궤적", "rmsd", "rmsf"))
        if "기존궤적" in s or "이미있는궤적" in s:
            return "analyze"
        if simulate and analysis:
            return "both"
        if simulate:
            return "simulate"
        if analysis:
            return "analyze"
    elif question_key == "md_metric":
        has_rmsd = "rmsd" in s
        has_rmsf = "rmsf" in s
        if has_rmsd and has_rmsf:
            return "both"
        if has_rmsd:
            return "rmsd"
        if has_rmsf:
            return "rmsf"
        if any(x in s for x in ("다른지표", "기타지표")):
            return "other"
    elif question_key == "md_reference":
        has_ref = any(x in s for x in ("참조구조", "기준구조", "reference"))
        has_atoms = any(x in s for x in ("원자선택", "선택기준", "atomselection"))
        if "아직" in s and "안" in s or "둘다없" in s:
            return "neither"
        if has_ref and has_atoms:
            return "both"
        if has_ref:
            return "reference_only"
        if has_atoms:
            return "atoms_only"
    elif question_key == "ppi_scope":
        if "허브" in s or "중심성" in s:
            return "hub"
        if "시각화" in s or "그림" in s:
            return "visual"
        if "연관관계만" in s or "연결만" in s:
            return "edges"
    elif question_key == "expression":
        if "count" in s or "카운트" in s:
            return "counts"
        if "정규화" in s:
            return "normalized"
    # 다른 항목은 예/아니요만으로 판단할 수 있는 제한적 질문
    if question_key in {"coexp_data", "vis_structure", "md_rmsf_selection"}:
        if s in {"네", "예", "응", "있어", "있음", "yes", "y"}:
            return "yes"
        if s in {"아니", "아니요", "없어", "없음", "no", "n"}:
            return "no"
    if question_key == "gene_list":
        if any(x in s for x in ("선행분석", "생성할예정", "분석뒤", "분석후")):
            return "upstream"
        if s in {"네", "예", "응", "있어", "있음", "yes", "y"}:
            return "yes"
        if s in {"아니", "아니요", "없어", "없음", "no", "n"}:
            return "no"
    if question_key == "binding_site":
        if s in {"네", "예", "응", "정했어", "yes", "y"}:
            return "known"
        if s in {"아니", "아니요", "아직", "안정했어", "no", "n"}:
            return "unknown"
    if question_key == "md_files":
        if "궤적만" in s:
            return "traj_only"
        if "둘다" in s and "없" in s:
            return "none"
        if "둘다" in s and "있" in s:
            return "both"
    # 'ㅇㅇ' 등을 다지선다 질문에서 임의의 답으로 연결하지 않음
    return None


def apply_answer(question_key, code, via="선택"):
    answers = st.session_state.bio_answers
    answers[question_key] = code
    st.session_state.bio_inferred_answers.pop(question_key, None)
    label = QUESTIONS[question_key]["options"][code]
    st.session_state.bio_history.append({
        "role": "assistant", "content": QUESTIONS[question_key]["prompt"]
    })
    st.session_state.bio_history.append({"role": "user", "content": label})
    # 저장은 확인하되 데이터 준비 완료나 결과 정확성을 주장하지 않음
    st.session_state.bio_history.append({
        "role": "assistant",
        "content": f"답변을 확인했습니다: {label}\n\n해당 내용을 추천 워크플로에 반영했습니다."
    })


def should_show_step(label, step, answers):
    """카탈로그 도구 ID 기준, 명시적 선택값에만 필터링 적용."""
    ids = set(step.get("tool_ids", []))
    if label == "COMPOUND_TARGET":
        if answers.get("target_mode") == "existing" and "swisstargetprediction" in ids:
            return False
        if answers.get("target_mode") == "predict" and "chembl" in ids:
            return False
    if label == "PPI":
        scope = answers.get("ppi_scope")
        if scope == "edges" and ("cytoscape" in ids or "cytonca" in ids):
            return False
        if scope == "visual" and "cytonca" in ids:
            return False
    if label == "MD":
        mode = answers.get("md_mode")
        if mode == "simulate" and "mdanalysis" in ids:
            return False
        if mode == "analyze" and "openmm" in ids:
            return False
    return True


def step_status(intent, step, answers):
    """사용자 선택과 카탈로그의 원래 조건부 여부를 분리해 표시한다."""
    ids = set(step.get("tool_ids", []))
    selected = False

    if intent == "COMPOUND_TARGET":
        mode = answers.get("target_mode")
        selected = (
            ("chembl" in ids and mode in {"existing", "both"})
            or ("swisstargetprediction" in ids and mode in {"predict", "both"})
        )
    elif intent == "MD":
        mode = answers.get("md_mode")
        selected = (
            ("openmm" in ids and mode in {"simulate", "both"})
            or ("mdanalysis" in ids and mode in {"analyze", "both"})
        )
    elif intent == "PPI":
        scope = answers.get("ppi_scope")
        selected = (
            ("string" in ids and scope in {"edges", "visual", "hub"})
            or ("cytoscape" in ids and scope in {"visual", "hub"})
            or ("cytonca" in ids and scope == "hub")
        )

    if selected:
        status = "사용자 선택 단계"
    elif step.get("required"):
        status = "요청된 기본 단계"
    else:
        status = "조건부 선택 단계"

    if intent == "DOCKING" and "autodock_vina" in ids:
        status += " · 구조 준비·검증 후 수행"
    return status


def preparation_tasks(intent, answers):
    """필요한 데이터 준비를 숨기지 않고 '선행 준비'로 표시한다."""
    items = []
    def add(title, detail):
        if title not in [x[0] for x in items]:
            items.append((title, detail))

    lig = answers.get("ligand_input")
    if intent == "COMPOUND_TARGET" and answers.get("target_mode") in {"predict", "both"}:
        if lig in ("none", "unsure", None):
            add("표적 예측용 화합물 정보 확인", "화합물의 구조 또는 유효한 구조 표현(SMILES 등)을 먼저 확보해야 합니다.")

    if intent == "DOCKING":
        if lig == "smiles":
            add("리간드 3D 구조 생성", "SMILES로부터 적절한 3D 구조를 생성하고 입체화학·양성자화 상태를 확인해야 합니다.")
        elif lig == "sdf_mol":
            status = answers.get("ligand_3d")
            if status == "no":
                add("리간드 3D 구조 생성", "SDF/MOL에 2D 구조만 포함되어 있다면 적절한 3D 좌표를 생성해야 합니다.")
            elif status != "yes":
                add("SDF/MOL의 3D 좌표 확인", "SDF/MOL 파일 확장자만으로는 3D 좌표 포함 여부를 판단할 수 없습니다.")
        elif lig in ("none", None, "unsure"):
            add("화합물 구조 확보", "분자 구조와 입체화학을 확인하고 도킹 가능한 3D 리간드를 준비해야 합니다.")

        p = answers.get("protein_state")
        if p == "no_target":
            add("도킹할 표적 단백질 선정", "표적 후보를 검토하여 실제 도킹 대상 단백질을 먼저 결정해야 합니다.")
        if p in ("no_target", "id_only", "unsure", None):
            add("표적 단백질 3D 구조 확보", "대상 표적에 적합한 수용체 구조를 확보하고 품질을 검토해야 합니다.")
        if p == "structure" and answers.get("target_mode") in {"predict", "both"}:
            match = answers.get("target_structure_match")
            if match == "mismatch":
                add("표적에 맞는 단백질 구조 새로 확보", "보유 구조와 선정한 표적이 다르다고 응답하셨습니다. 해당 표적에 적합한 3D 구조를 새로 확보해야 합니다.")
            elif match == "no_candidate":
                add("표적 후보 선정 후 구조 대조", "표적 후보를 먼저 선정한 후, 보유한 구조가 실제 해당 후보에 속하는지 확인해야 합니다.")
            elif match != "matched":
                add("표적 후보와 보유 구조 일치 여부 확인", "보유 구조가 선택한 표적 후보에 해당하는지 식별자·종·서열·구조 범위를 대조해야 합니다.")
        add("도킹 입력 전처리", "수용체·리간드의 양성자화 및 전하 등을 검토하고 PDBQT 등의 입력 파일을 준비해야 합니다.")
        # 새로운 표적 예측이라면, 구조와 표적의 대응이 확인된 다음 탐색 영역을 정한다.
        site_can_be_assessed = (
            p == "structure"
            and (
                answers.get("target_mode") not in {"predict", "both"}
                or answers.get("target_structure_match") == "matched"
            )
        )
        if site_can_be_assessed and answers.get("binding_site") in ("unknown", "unsure", None):
            add("결합 부위 및 탐색 박스 설정", "알려진 결합 부위가 없다면 관련 근거를 검토하여 탐색 영역을 결정해야 합니다.")

    if intent == "MD":
        mode = answers.get("md_mode")
        if mode in ("simulate", "both", "unsure", None):
            add("시뮬레이션 시스템 준비", "적절한 시작 구조, 힘장, 용매·이온, 리간드 파라미터 및 평형화 조건을 준비해야 합니다.")
        if mode == "analyze":
            files = answers.get("md_files")
            if files == "traj_only":
                add("호환 토폴로지 확보", "해당 궤적과 호환되는 토폴로지 정보가 필요합니다.")
            elif files in ("none", "unsure", None):
                add("궤적·토폴로지 확인", "MDAnalysis에 입력할 수 있는 호환 궤적 및 토폴로지를 확보하고 확인해야 합니다.")
        if mode in {"analyze", "both"} and answers.get("md_metric") == "rmsf" and answers.get("md_rmsf_selection") != "yes":
            add(
                "RMSF 원자·잔기 선택 기준 확인",
                "적절한 원자 선택과 구조 정렬 기준을 결정해야 합니다."
            )
        if mode in {"analyze", "both"} and answers.get("md_metric") in {"rmsd", "both"} and answers.get("md_reference") != "both":
            add(
                "RMSD 계산 기준 확인",
                "궤적에 사용할 참조 구조와 원자 선택 집합을 정의한 후 정렬 및 RMSD를 계산해야 합니다."
            )
    if intent == "DEG":
        exp = answers.get("expression")
        if exp == "counts":
            add("데이터 유형에 맞는 분석 설계", "RNA-seq count 데이터는 표본 설계와 반복·배치 정보를 확인하고, limma 사용 시 voom 등의 절차를 검토해야 합니다.")
        elif exp in ("none", "unsure", None):
            add("발현 데이터 및 비교군 정보 확인", "분석에 필요한 발현 데이터와 조건·반복·배치 정보를 확보해야 합니다.")
    if intent == "COEXPRESSION" and answers.get("coexp_data") in ("no", "unsure", None):
        add("샘플별 발현 행렬 확보", "WGCNA 분석에는 충분한 수의 독립 샘플에서 품질관리된 발현 행렬이 필요합니다.")
    if intent == "ENRICHMENT":
        if answers.get("gene_list") == "upstream":
            add(
                "선행 유전자 목록 생성·검토",
                "질환 관련 분석에서 실제 유전자 목록을 생성·검토한 다음 "
                "이를 풍부도 분석 입력으로 사용해야 합니다. 배경 유전자 집합도 정의해야 합니다."
            )
        elif answers.get("gene_list") in ("no", "unsure", None):
            add("유전자 목록 확보", "분석할 유전자 목록과 적절한 배경 유전자 집합을 정의해야 합니다.")
    if intent == "STRUCTURE_VIS" and answers.get("vis_structure") in ("no", "unsure", None):
        add("표시할 구조 확보", "시각화할 분자의 적절한 3D 구조를 먼저 확보해야 합니다.")
    return items


def filtered_connections(ordered, answers, catalog, prediction=None):
    """Display only grounded conditional dependencies, not blanket prerequisites."""
    return get_workflow_connections(ordered, catalog, prediction, answers)


def render_answer_summary(ordered, answers):
    st.subheader("3. 현재까지 확인된 연구 조건")
    st.caption("입력 문장과 추가 답변에서 확인한 조건을 정리했습니다. 입력 파일 및 생물학적 적합성을 자동 검증한 결과는 아닙니다.")

    if not answers:
        st.info("아직 확인된 추가 답변이 없습니다. 위 질문에 답변하시면 여기에 반영됩니다.")
        return

    for key, code in answers.items():
        question = QUESTIONS.get(key)
        if not question:
            continue
        value = question["options"].get(code, code)
        provenance = st.session_state.bio_inferred_answers.get(key)
        suffix = " (최초 입력 문장에서 파악됨)" if provenance else ""
        st.markdown(f"- **{question['prompt']}**: {value}{suffix}")

    if (
        "COMPOUND_TARGET" in ordered
        and "DOCKING" in ordered
        and answers.get("target_mode") in {"predict", "both"}
        and answers.get("protein_state") == "structure"
    ):
        status = answers.get("target_structure_match")
        if status == "matched":
            st.info("보유한 구조와 표적 후보가 일치한다고 응답하셨습니다. 이는 사용자의 답변이며 파일 및 식별자를 직접 대조한 결과는 아닙니다.")
        elif status == "mismatch":
            st.warning("선정한 표적과 보유 구조가 다르다고 응답하셨습니다. 도킹 전에 해당 표적의 구조를 새로 확보해야 합니다.")
        elif status == "no_candidate":
            st.warning("표적 후보가 아직 선정되지 않았습니다. 후보를 먼저 선정한 후 보유 단백질 구조와 일치하는지 확인해 주십시오.")
        elif status == "unverified":
            st.warning("표적 후보는 선정했으나 보유 단백질 구조와의 일치 여부가 아직 확인되지 않았습니다. 구조를 대조한 후 도킹을 진행해 주십시오.")
        elif status in {"unsure", None}:
            st.warning("표적 후보와 보유 단백질 구조의 일치 여부가 확인되지 않았습니다. 확인 전에는 도킹 입력 준비가 완료된 것으로 판단하지 않습니다.")


def render_workflow(ordered, answers, catalog, prediction):
    st.subheader("4. 조건부 추천 워크플로")
    st.caption(
        "'사용자 선택 단계'는 수행 의도를 명시한 단계이지, "
        "실행 준비나 실제 데이터 검증이 완료되었다는 의미는 아닙니다. "
        "선행 준비 작업은 별도로 표시합니다."
    )
    st.write(" → ".join(catalog["intents"][label]["name_ko"] for label in ordered))
    if "MD_SIMULATION" in prediction.get("completed_subtasks", []):
        st.info(
            "기존 MD 시뮬레이션은 완료한 작업으로 인식하여 OpenMM 신규 시뮬레이션을 추천에서 제외합니다. "
            "궤적 분석에는 MDAnalysis를 안내합니다."
        )

    if "MD_TRAJECTORY" in prediction.get("available_inputs", []):
        st.info("기존 MD 궤적이 있는 것으로 진술되어 OpenMM 신규 시뮬레이션 단계를 제외합니다. 파일 적합성은 검증되지 않았습니다.")
    if "PPI_NETWORK" in prediction.get("completed_subtasks", []):
        st.info("이미 생성된 STRING 네트워크를 활용합니다. STRING 네트워크 재생성 대신 Cytoscape·CytoNCA 등 후속 분석 단계를 표시합니다.")

    step_no = 1
    for label in ordered:
        intent = catalog["intents"][label]
        st.markdown(f"### {intent['name_ko']}")
        prep = preparation_tasks(label, answers)
        for title, detail in prep:
            st.warning(f"**{step_no}. 선행 준비 — {title}**\n\n{detail}")
            step_no += 1

        steps = [
            step for step in select_workflow_steps(
                label, intent["workflow_steps"], prediction
            )
            if should_show_step(label, step, answers)
        ]
        for step in steps:
            status = step_status(label, step, answers)
            with st.expander(f"{step_no}. {step['title']} — {status}", expanded=step["required"]):
                st.markdown(f"**목적:** {step['purpose']}")
                st.markdown(f"**적용 조건:** {step['condition']}")
                if step.get("input_from"):
                    show_items("앞 단계 입력 의존성(카탈로그 참조)", step["input_from"])
                if len(step["tool_ids"]) > 1:
                    st.info("이 단계는 대안 도구 묶음입니다. 목록의 모든 도구를 실행하도록 확정한 것은 아니며, 실행 환경과 목적에 맞춰 선택해야 합니다.")
                for tool_id in step["tool_ids"]:
                    tool = catalog["tools"][tool_id]
                    st.markdown(f"#### 🔧 {tool['name']}")
                    st.write(tool["role"])
                    show_items("필요한 입력", tool.get("inputs", []))
                    show_items("예상 출력", tool.get("outputs", []))
                    show_items("선행 조건", tool.get("prerequisites", []))
                    show_items("주의사항", tool.get("limitations", []))
                    if tool.get("official_url"):
                        st.markdown(f"[공식 사이트]({tool['official_url']})")
            step_no += 1

    rules = filtered_connections(ordered, answers, catalog, prediction)
    if rules:
        st.subheader("5. 분석 간 조건부 연결")
        for rule in rules:
            st.markdown(f"**{rule['before']} → {rule['after']}** — {rule['when']}")
            if (
                (rule["before"], rule["after"]) == ("COMPOUND_TARGET", "DOCKING")
                and answers.get("target_mode") in {"predict", "both"}
                and answers.get("target_structure_match") != "matched"
            ):
                st.caption("표적 후보와 도킹 수용체 구조의 일치 여부가 확인되지 않아 해당 연결은 여전히 조건부입니다.")
    if "DOCKING" in ordered and "MD" in ordered and answers.get("md_mode") == "analyze":
        st.info("기존 MD 궤적 분석을 새로운 도킹의 직접 후속 단계로 가정하지 않습니다. 도킹 작업과 기존 궤적 분석은 별개의 작업일 수 있습니다.")


def render_chat(ordered):
    st.subheader("2. 추가 확인 대화")
    st.caption("선택지를 고르거나 문장으로 답변하실 수 있습니다. 답변을 명확히 해석할 수 없는 경우 다시 확인하겠습니다.")
    answers = st.session_state.bio_answers

    for item in st.session_state.bio_history:
        with st.chat_message(item["role"]):
            st.write(item["content"])

    pending = next_question(ordered, answers)
    if pending is None:
        st.success("추가 질문에 대한 답변을 모두 받았습니다. 다만 미확인 선행 조건이 있을 수 있으므로 아래 추천 워크플로를 검토해 주십시오.")
    else:
        question = QUESTIONS[pending]
        with st.chat_message("assistant"):
            st.write(question["prompt"])
            with st.form(f"bio_question_{pending}"):
                options = question["options"]
                codes = list(options.keys())
                picked = st.radio("답변 선택", codes, format_func=lambda x: options[x], key=f"pick_{pending}")
                c1, c2 = st.columns([3, 1])
                with c1:
                    submit = st.form_submit_button("선택한 답변 반영", type="primary", use_container_width=True)
                with c2:
                    skip = st.form_submit_button("잘 모르겠습니다", use_container_width=True)
            if submit:
                apply_answer(pending, picked)
                st.rerun()
            if skip:
                fallback = "unsure" if "unsure" in options else ("unknown" if "unknown" in options else None)
                if fallback:
                    apply_answer(pending, fallback)
                    st.rerun()

        free_text = st.chat_input("문장으로 답변하기 (예: SDF/MOL 파일을 보유하고 있습니다)")
        if free_text and free_text.strip():
            parsed = interpret_answer(pending, free_text)
            if parsed is None:
                st.session_state.bio_history.append({"role": "user", "content": free_text.strip()})
                st.session_state.bio_history.append({
                    "role": "assistant",
                    "content": "입력하신 답변을 선택지와 명확하게 연결하기 어렵습니다. 임의로 추천을 변경하지 않겠습니다. 아래 선택지 중 가장 가까운 항목을 선택해 주십시오."
                })
            else:
                apply_answer(pending, parsed)
            st.rerun()

    if answers:
        with st.expander("지금까지 확인한 답변 확인·수정"):
            st.caption("답변을 수정하면 변경된 조건에 맞지 않는 후속 답변은 자동으로 정리됩니다.")
            with st.form("bio_edit_answers"):
                edited = {}
                for key, value in answers.items():
                    options = QUESTIONS[key]["options"]
                    codes = list(options.keys())
                    edited[key] = st.selectbox(
                        QUESTIONS[key]["prompt"], codes,
                        index=codes.index(value) if value in codes else 0,
                        format_func=lambda code, mapping=options: mapping[code],
                        key=f"edit_{key}"
                    )
                save = st.form_submit_button("수정한 답변 적용")
            if save:
                st.session_state.bio_answers = edited
                st.session_state.bio_inferred_answers = {
                    key: reason
                    for key, reason in st.session_state.bio_inferred_answers.items()
                    if edited.get(key) == answers.get(key)
                }
                # 상위 답변이 바뀌어 불필요해진 종속 질문 제거
                if edited.get("ligand_input") != "sdf_mol":
                    st.session_state.bio_answers.pop("ligand_3d", None)
                if edited.get("protein_state") != "structure":
                    st.session_state.bio_answers.pop("binding_site", None)
                    st.session_state.bio_answers.pop("target_structure_match", None)
                if edited.get("target_mode") not in {"predict", "both"}:
                    st.session_state.bio_answers.pop("target_structure_match", None)
                if edited.get("target_structure_match") != "matched" and edited.get("target_mode") in {"predict", "both"}:
                    st.session_state.bio_answers.pop("binding_site", None)
                if edited.get("md_mode") != "analyze":
                    st.session_state.bio_answers.pop("md_files", None)
                if edited.get("md_mode") not in {"analyze", "both"}:
                    st.session_state.bio_answers.pop("md_metric", None)
                    st.session_state.bio_answers.pop("md_reference", None)
                    st.session_state.bio_answers.pop("md_rmsf_selection", None)
                elif edited.get("md_metric") not in {"rmsd", "both"}:
                    st.session_state.bio_answers.pop("md_reference", None)
                if edited.get("md_metric") != "rmsf":
                    st.session_state.bio_answers.pop("md_rmsf_selection", None)
                if edited.get("md_mode") not in {"analyze", "both"}:
                    st.session_state.bio_answers.pop("md_reference", None)
                st.session_state.bio_history.append({"role": "assistant", "content": "수정한 답변을 기준으로 추천 워크플로를 다시 구성했습니다."})
                st.rerun()


def main():
    default_state()
    st.title("🧬 BioWorkflow AI")
    st.caption("자연어 기반 생물정보학 워크플로 및 도구 추천 — 대화형 버전")
    st.write("연구 목적을 입력하시면 NLP 모델이 분석 의도를 분류하고 필요한 정보를 추가로 확인하여 조건부 워크플로를 추천합니다.")

    with st.form("bio_initial_request"):
        user_text = st.text_area("어떤 분석을 수행하고자 하십니까?", value=st.session_state.bio_query,
            placeholder="약물 표적을 찾고 도킹한 다음 MD 분석까지 수행하고 싶습니다.", height=100)
        submitted = st.form_submit_button("분석 목적 확인", type="primary")
    if submitted:
        if not user_text.strip():
            st.warning("수행하려는 분석 내용을 입력해 주십시오.")
            st.stop()
        reset_for_query(user_text.strip())
        st.rerun()

    if not st.session_state.bio_query:
        st.info("위 입력란에 연구 목적을 작성해 주십시오.")
        return

    try:
        catalog, type_model, intent_model, encoder = get_resources()
        raw = predict_request(st.session_state.bio_query, type_model, intent_model, encoder)
        result = refine_intents(st.session_state.bio_query, raw)
        result = apply_scope_guard(st.session_state.bio_query, result)
        result = refine_workflow_intents(st.session_state.bio_query, result)
        seed_answers_from_query(st.session_state.bio_query, result)
    except Exception as exc:
        st.error(f"모델·카탈로그 실행 오류: {exc}")
        return

    st.divider()
    st.subheader("1. NLP 분석 결과")
    c1, c2 = st.columns(2)
    c1.metric("요청 유형", result["request_type"])
    c2.metric("원래 요청 유형 모델 점수", f"{result['type_confidence']:.3f}")
    if result.get("model_request_type") != result.get("request_type"):
        st.caption(
            f"모델 원래 예측: {result.get('model_request_type')} · "
            "후처리 규칙이 최종 요청 유형을 수정했습니다. "
            "표시된 점수는 보정 후 요청 유형의 확률이 아닙니다."
        )
    if result.get("unsupported_tasks"):
        st.warning(
            "현재 지원하지 않는 작업: "
            + ", ".join(result["unsupported_tasks"])
        )
        if result.get("scope_status") == "PARTIAL_SUPPORT":
            st.info(
                "지원 범위 내의 분석도 함께 언급되었습니다. "
                "아래의 추천 목적이 실제로 요청한 지원 작업에 해당하는지 확인해 주십시오. "
                "미지원 작업의 수행 절차는 제공하지 않습니다."
            )
        elif result.get("scope_status") == "OUT_OF_SCOPE":
            st.info("현재 도구 카탈로그에서 지원하지 않는 분석 요청입니다.")
    if result.get("completed_intents"):
        st.info("이미 완료한 분석: " + ", ".join(result["completed_intents"]))
    if result.get("excluded_intents"):
        st.info("사용자가 제외한 분석: " + ", ".join(result["excluded_intents"]))
    if result.get("review_candidates"):
        st.warning("검토가 필요한 모델 후보: " + ", ".join(result["review_candidates"]))
    if result.get("rule_removed"):
        st.info("문맥상 새 분석 요청이 아닌 항목: " + ", ".join(result["rule_removed"]))
    if result.get("completed_subtasks") and "PPI_NETWORK" in result["completed_subtasks"]:
        st.info("기존 STRING 네트워크가 완료된 작업으로 인식되어 STRING 재생성 단계를 제외합니다.")
    if result.get("needs_clarification"):
        st.warning("수행할 분석 목적을 명확히 확인하지 못했습니다. 새로 수행하려는 분석을 구체적으로 작성해 주십시오.")
        return
    if result["request_type"] != "SPECIFIC_TASK":
        if result["request_type"] == "OUT_OF_SCOPE":
            st.info("현재 지원하는 9개 분석 목적의 범위 밖으로 분류되어 워크플로를 생성하지 않습니다.")
        elif result["request_type"] == "BROAD_GOAL":
            st.info("연구 주제·방향을 구상하는 요청으로 분류했습니다. 지원 분석 목적 중 원하는 구체적 작업이나 보유 데이터를 정한 뒤 다시 입력해 주십시오.")
        elif result["request_type"] == "NEEDS_CLARIFICATION":
            st.info("현재 보유한 자료만으로는 수행할 작업이 정해지지 않았습니다. DEG, 공동발현, 도킹, MD 등 원하는 분석 목적을 알려주십시오.")
        else:
            st.info("입력하신 요청을 구체적인 분석 작업으로 분류하지 못했습니다. 보유 데이터와 수행하려는 분석 작업을 구체적으로 작성해 주십시오.")
        return
    labels = result.get("intent_labels", [])
    if not labels:
        st.warning("확정된 분석 목적이 없습니다. 수행하려는 분석 목적을 구체적으로 작성해 주십시오.")
        return
    try:
        ordered = order_intents(labels, catalog)
    except Exception as exc:
        st.error(f"워크플로 순서 처리 오류: {exc}")
        return
    for label in ordered:
        intent = catalog["intents"][label]
        source = "규칙 기반 보완" if label in result.get("rule_added", []) else "모델 예측"
        score = result.get("intent_scores", {}).get(label)
        score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "정보 없음"
        st.markdown(f"- **{intent['name_ko']}** (`{label}`) — 모델 점수 {score_text} · {source}")
    st.caption("모델 점수는 보정된 정답 확률이 아닙니다. 후처리 규칙은 별도로 적용되며, 도구 추천 결과가 실제 데이터 검증을 의미하지는 않습니다.")

    st.divider()
    render_chat(ordered)
    st.divider()
    render_answer_summary(ordered, st.session_state.bio_answers)
    st.divider()
    render_workflow(ordered, st.session_state.bio_answers, catalog, result)
    st.divider()
    st.caption("구조 파일·생물학적 적합성·예측 성능을 직접 검증하지 않았습니다. 모든 조건부 단계가 필수인 것은 아니며, 본 시스템은 범용 GPT와 같은 자유 대화 모델이 아닙니다.")


if __name__ == "__main__":
    main()
