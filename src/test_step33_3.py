"""STEP33-3 development regression checks (no real model files required).

Run from project root:
  python src/test_step33_3.py
These checks are NOT an independent benchmark.
"""
from __future__ import annotations
import json
from pathlib import Path

from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents
from workflow_engine import order_intents, get_workflow_connections
from evaluate_workflow_step33_3 import load_ui_projector, project_initial_web, enrich_projection

ROOT = Path(__file__).resolve().parent.parent
CATALOG = json.loads((ROOT / "configs" / "tool_catalog.json").read_text(encoding="utf-8"))
LABELS = list(CATALOG["intents"])


def predict(text, labels=(), req_type="SPECIFIC_TASK"):
    raw = {
        "request_type": req_type,
        "type_confidence": 0.64,
        "intent_labels": list(labels),
        "intent_scores": {lab: 0.68 if lab in labels else 0.12 for lab in LABELS},
    }
    return refine_workflow_intents(text, apply_scope_guard(text, refine_intents(text, raw)))


def project(text, labels):
    p = predict(text, labels)
    ui = load_ui_projector(ROOT)
    projected = project_initial_web(text, p, CATALOG, ui)
    return p, projected, enrich_projection(projected, text, CATALOG, ui)


def run():
    cases = [
        ("ChEMBL 기존 조회",
         "ChEMBL ID가 있는 화합물의 기존 표적과 실험 활성값을 조회하려 합니다.",
         ["COMPOUND_TARGET"], {"target_mode":"existing"}, {"chembl"}, {"swisstargetprediction"}),
        ("새 MD 시뮬레이션",
         "복합체에 용매와 이온을 넣고 나노초 단위의 molecular dynamics 시뮬레이션을 새로 실행할 계획입니다.",
         ["MD"], {"md_mode":"simulate"}, {"openmm"}, {"mdanalysis"}),
        ("새 도킹과 MD 후 궤적 분석",
         "먼저 약물–단백질 도킹을 수행하고, 선택한 자세로 MD 시뮬레이션을 돌린 후 궤적을 분석하려고 합니다.",
         ["DOCKING","MD"], {"md_mode":"both"}, {"openmm","mdanalysis","autodock_vina"}, set()),
        ("네트워크 구축 후 허브 선정",
         "단백질 연관 네트워크를 구축한 뒤 허브 단백질 몇 개를 골라 해당 단백질들의 3D 구조를 시각화하고 싶습니다.",
         ["PPI","STRUCTURE_VIS"], {"ppi_scope":"hub"}, {"string","cytoscape","cytonca"}, set()),
        ("화합물 새 표적과 신규 MD",
         "천연물의 표적 후보를 알아낸 뒤 해당 단백질에 도킹하고, 선정한 포즈로 MD 시뮬레이션을 진행하겠습니다.",
         ["COMPOUND_TARGET","DOCKING","MD"], {"target_mode":"predict","md_mode":"simulate"}, {"swisstargetprediction","openmm"}, {"chembl"}),
        ("PPI 네트워크 핵심 단백질",
         "암 조직과 정상 조직에서 발현이 달라지는 유전자를 찾고, 이 유전자들의 PPI 네트워크에서 핵심 단백질을 고른 다음 3D 구조도 확인하고 싶어.",
         ["DEG","PPI","STRUCTURE_VIS"], {"ppi_scope":"hub"}, {"cytoscape","cytonca"}, set()),
        ("이미 완료한 MD에서 RMSD만",
         "도킹이랑 MD 시뮬레이션은 이미 끝났어. 저장된 trajectory와 topology 파일로 RMSD만 계산하고 싶은데 어떤 툴이 필요해?",
         ["MD"], {"md_mode":"analyze","md_files":"both"}, {"mdanalysis"}, {"openmm"}),
        ("STRING 네트워크 후속 분석",
         "STRING에서 단백질 연관 네트워크를 이미 만들었습니다. 이 파일을 이용해 허브 단백질의 중심성을 구하겠습니다.",
         ["PPI"], {"ppi_scope":"hub"}, {"cytoscape","cytonca"}, {"string"}),
        ("웹 시각화 도구",
         "단백질의 tertiary structure를 웹브라우저에서 회전해 보며 특정 잔기를 강조하려 합니다.",
         ["STRUCTURE_VIS"], {}, {"py3dmol"}, {"pymol"}),
    ]
    count = 0
    for title, text, labels, answers, must, forbidden in cases:
        prediction, p, proj = project(text, labels)
        actual = proj["inferred_answers"]
        for k, v in answers.items():
            assert actual.get(k) == v, (title, k, actual)
            assert p["next_question_key"] != k, (title, "repeated question", k)
        tools = set(proj["displayed_tool_ids"])
        assert must.issubset(tools), (title, "missing tools", must - tools)
        assert not (forbidden & tools), (title, "forbidden tools", forbidden & tools)
        print("PASS:", title)
        count += 1

    link_text = "질환 연관 유전자 목록을 정리하고, 그 유전자 집합의 pathway enrichment도 수행하고 싶습니다."
    prediction, p, projected = project(link_text, ["DISEASE_GENE","ENRICHMENT"])
    assert prediction["workflow_context"].get("enrichment_input_source") == "DISEASE_GENE"
    assert ["DISEASE_GENE","ENRICHMENT"] in p["displayed_edges"]
    assert p["inferred_answers"].get("gene_list") == "upstream", "Future gene list must not be claimed as already held"
    print("PASS: 질환 연관 유전자 → 그 목록을 enrichment에 사용 (조건부 연결)")
    count += 1

    unrelated_text = "질환 연관 유전자를 조사하고, 별도의 다른 데이터 유전자 목록으로 enrichment를 수행하겠습니다."
    prediction, p, projected = project(unrelated_text, ["DISEASE_GENE","ENRICHMENT"])
    assert ["DISEASE_GENE","ENRICHMENT"] not in p["displayed_edges"], p["displayed_edges"]
    print("PASS: 무관한 유전자 목록은 자동 연결 금지")
    count += 1

    simple_text = "질환 관련 유전자를 조사하고, 별도의 유전자 분석을 진행합니다."
    prediction, p, projected = project(simple_text, ["DISEASE_GENE"])
    assert not any(e[0] == "DISEASE_GENE" and e[1] == "ENRICHMENT" for e in p["displayed_edges"])
    print("PASS: 단일 질환 분석에는 ENRICHMENT 연결 생성 금지")
    count += 1

    no_ref = "단백질 허브 후보를 알고 있지만, 이번에는 STRING에서 연관 관계 엣지만 확인하겠습니다."
    prediction, p, projected = project(no_ref, ["PPI"])
    # The word '허브' alone is not an instruction to calculate hub centrality.
    assert p["inferred_answers"].get("ppi_scope") != "hub", p
    print("PASS: 허브라는 용어 언급만으로 중심성 계산을 확정하지 않음")
    count += 1

    open_text = "새 MD 시뮬레이션을 한 뒤 RMSD 계산까지 진행하려고 합니다."
    _, p, proj = project(open_text, ["MD"])
    assert p["inferred_answers"].get("md_mode") == "both"
    print("PASS: 새 시뮬레이션 + RMSD 계산을 두 단계로 확인")
    count += 1

    rmsf_text = "시뮬레이션 궤적 DCD와 topology 파일이 있습니다. RMSF만 계산하고 싶습니다."
    prediction, p, proj = project(rmsf_text, ["MD"])
    assert p["inferred_answers"].get("md_metric") == "rmsf", p
    assert p["next_question_key"] != "md_reference", p
    assert p["next_question_key"] == "md_rmsf_selection", p
    print("PASS: RMSF만 요청했으면 불필요한 RMSD 참조 구조 질문을 하지 않음")
    count += 1

    print(f"PASS: STEP 33-3 {count} development regression checks (mocked classifier)")


if __name__ == "__main__":
    run()
