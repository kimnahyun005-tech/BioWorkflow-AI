"""STEP 33-2 development regression checks, using fake classifier outputs.

NOT an independent evaluation. No trained model or Streamlit server is needed.
Run: python src/test_step33_2.py
"""
from __future__ import annotations

import json
from pathlib import Path

from intent_rules import refine_intents
from scope_guard import apply_scope_guard
from intent_refinement_step33_2 import refine_workflow_intents
from workflow_engine import select_workflow_steps, order_intents
from evaluate_workflow_step33_2 import load_ui_projector, project_initial_web, enrich_projection

ROOT = Path(__file__).resolve().parent.parent
CATALOG = json.loads((ROOT / "configs" / "tool_catalog.json").read_text(encoding="utf-8"))
ALL = list(CATALOG["intents"])


def prediction(text, raw_intents=(), request_type="SPECIFIC_TASK"):
    model = {
        "request_type": request_type,
        "type_confidence": 0.55,
        "intent_labels": list(raw_intents),
        "intent_scores": {k: (0.64 if k in raw_intents else 0.20) for k in ALL},
    }
    return refine_workflow_intents(
        text, apply_scope_guard(text, refine_intents(text, model))
    )


def visible_tools(result):
    return [
        tool_id
        for intent in order_intents(result["intent_labels"], CATALOG)
        for step in select_workflow_steps(
            intent, CATALOG["intents"][intent]["workflow_steps"], result
        )
        for tool_id in step["tool_ids"]
    ]


def verify(name, text, expected_labels, raw_intents=(), request_type="SPECIFIC_TASK",
           expected_type=None, must_show=(), must_hide=(), expected_context=None):
    result = prediction(text, raw_intents, request_type)
    actual = set(result["intent_labels"])
    assert actual == set(expected_labels), (name, "intent", sorted(actual), sorted(expected_labels))
    if expected_type is not None:
        assert result["request_type"] == expected_type, (name, "type", result["request_type"])
    tools = visible_tools(result)
    for tool in must_show:
        assert tool in tools, (name, "missing", tool, tools)
    for tool in must_hide:
        assert tool not in tools, (name, "forbidden", tool, tools)
    if expected_context:
        for field, expected in expected_context.items():
            assert result.get("workflow_context", {}).get(field) == expected, (
                name, "context", field, result.get("workflow_context", {}).get(field), expected
            )
    print("PASS:", name)
    return result


def main():
    verify("질병 연관 유전자 자료 탐색",
        "만성 간 섬유화와 연관된 유전자를 공개 자료에서 확인하고 싶습니다.",
        ["DISEASE_GENE"], must_show=["genecards"])
    verify("화합물 구조로 새로운 단백질 표적 추정",
        "식물 유래 저분자의 SMILES를 보유했으며 잠재적 단백질 표적을 추정하고 싶습니다.",
        ["COMPOUND_TARGET"], must_show=["swisstargetprediction"],
        expected_context={"target_mode_hint":"predict"})
    verify("SMILES 기반 타겟 찾기",
        "SMILES가 있는데 이 화합물의 타겟을 몰라 가능한 단백질 표적을 찾으려 합니다.",
        ["COMPOUND_TARGET"])
    verify("단백질 네트워크 연결 점수",
        "유전자 목록을 넣고 단백질 연결 엣지와 근거 점수를 확인하겠습니다.",
        ["PPI"], must_show=["string"])
    verify("영어 KEGG enrichment 표현",
        "차등발현 분석은 완료했습니다. KEGG pathway enrichment를 새로 진행합니다.",
        ["ENRICHMENT"], must_show=["gprofiler"], must_hide=["limma"])
    verify("pathway enrichment 후속 분석",
        "질환 관련 유전자 목록의 pathway enrichment를 하려고 합니다.",
        ["DISEASE_GENE", "ENRICHMENT"], must_show=["gprofiler"])
    verify("WGCNA만 요청, DEG 모델 과잉 예측 제외",
        "샘플별 발현 행렬에서 WGCNA 공동발현 모듈을 만들고 싶습니다.",
        ["COEXPRESSION"], raw_intents=["DEG", "COEXPRESSION"],
        must_show=["wgcna"], must_hide=["limma"])
    verify("기존 DEG 목록 언급은 새 DEG 분석 아님",
        "DEG 목록은 이미 있지만 그걸로는 부족해 샘플별 발현행렬로 공동발현 네트워크를 분석하고 싶습니다.",
        ["COEXPRESSION"], raw_intents=["DEG", "COEXPRESSION"],
        must_hide=["limma"])
    verify("DEG와 WGCNA 명시적 동시 요청 유지",
        "대조군과 실험군의 DEG를 찾는 분석과 WGCNA 공동발현 분석을 각각 수행합니다.",
        ["DEG", "COEXPRESSION"], raw_intents=["DEG", "COEXPRESSION"],
        must_show=["limma", "wgcna"])
    verify("도킹 입력 구조는 별도 시각화 요청 아님",
        "리간드 구조와 결합 포켓을 준비했습니다. 결합 자세를 계산하려 합니다.",
        ["DOCKING"], raw_intents=["DOCKING", "STRUCTURE_VIS"],
        must_show=["autodock_vina"])
    verify("PDB 리간드 색상 표시만 요청",
        "PDB 파일의 알파나선과 결합 리간드를 색상으로 표시해 주세요.",
        ["STRUCTURE_VIS"], raw_intents=["DOCKING", "STRUCTURE_VIS"],
        must_hide=["autodock_vina"])
    verify("이미 만들어진 STRING 네트워크 후속 허브 분석",
        "STRING에서 단백질 연관 네트워크를 이미 만들었습니다. 이 파일을 이용해 허브 단백질의 중심성을 구하겠습니다.",
        ["PPI"], raw_intents=["PPI"], must_show=["cytoscape", "cytonca"],
        must_hide=["string"], expected_context={"ppi_scope_hint":"hub"})
    verify("기존 DCD 궤적의 RMSF 분석",
        "시뮬레이션 궤적 DCD와 topology 파일이 있습니다. RMSF를 계산하고 싶습니다.",
        ["MD"], raw_intents=["MD"], must_show=["mdanalysis"],
        must_hide=["openmm"], expected_context={"md_mode_hint":"analyze"})
    verify("새 MD 시뮬레이션은 제외하지 않음",
        "기존 궤적이 있어도 이번에는 새로 MD 시뮬레이션을 수행하고 싶습니다.",
        ["MD"], raw_intents=["MD"], must_show=["openmm"])
    verify("이미 완료된 도킹·MD, RMSD만 요청",
        "도킹이랑 MD 시뮬레이션은 이미 끝났어. 저장된 trajectory와 topology 파일로 RMSD만 계산하고 싶어.",
        ["MD"], raw_intents=["MD"], must_show=["mdanalysis"],
        must_hide=["openmm", "autodock_vina"])
    verify("도킹 수행 제외, PyMOL만",
        "도킹은 수행하지 않고 PyMOL에서 단백질 입체구조 그림만 저장하겠습니다.",
        ["STRUCTURE_VIS"], raw_intents=["STRUCTURE_VIS"],
        must_show=["pymol"], must_hide=["autodock_vina", "py3dmol"])
    verify("웹브라우저에서 분자 구조 회전",
        "단백질 3D 구조를 웹브라우저에서 회전하며 특정 잔기를 강조해 보여주세요.",
        ["STRUCTURE_VIS"], raw_intents=["STRUCTURE_VIS"],
        must_show=["py3dmol"], must_hide=["pymol"])
    verify("명시적으로 목표 미정이면 질문부터",
        "유전자 관련 자료는 있지만 목표는 아직 정하지 못했습니다. 어떤 프로그램을 써야 하나요?",
        [], raw_intents=["DISEASE_GENE"], expected_type="NEEDS_CLARIFICATION",
        must_hide=["genecards"])
    verify("ATAC-seq 미지원 요청은 유지",
        "ATAC-seq에서 염색질 접근성 피크를 찾고 싶습니다.",
        [], raw_intents=["DEG"], expected_type="OUT_OF_SCOPE",
        must_hide=["limma"])
    verify("미지원과 지원 분석 복합",
        "ATAC-seq에서 염색질 접근성 피크를 찾고 RNA-seq 차등발현 분석도 수행하고 싶습니다.",
        ["DEG"], raw_intents=["DEG"], expected_type="SPECIFIC_TASK",
        must_show=["limma"])

    # AST-based page projector checks *actual* app.py decision functions.
    projector = load_ui_projector(ROOT)
    cases = [
        ("기존 네트워크 후속 허브", "STRING에서 단백질 네트워크를 이미 만들었습니다. 이 네트워크 파일로 허브 중심성을 분석하겠습니다.", ["PPI"],
         {"ppi_scope":"hub"}, {"string"}, {"cytoscape", "cytonca"}),
        ("기존 DCD + topology", "시뮬레이션 궤적 DCD와 topology 파일이 있습니다. 잔기별 RMSF 계산을 원합니다.", ["MD"],
         {"md_mode":"analyze", "md_files":"both"}, {"openmm"}, {"mdanalysis"}),
        ("브라우저 py3Dmol", "단백질 3D 구조를 웹브라우저에서 회전해서 보여주세요.", ["STRUCTURE_VIS"],
         {}, {"pymol"}, {"py3dmol"}),
        ("단백질 표적 예측", "천연물의 SMILES 구조에서 잠재적 단백질 표적을 추정하고 싶습니다.", ["COMPOUND_TARGET"],
         {"target_mode":"predict"}, {"chembl"}, {"swisstargetprediction"}),
    ]
    for title, text, intent_labels, expected_answers, hide, show in cases:
        p = prediction(text, intent_labels)
        projected = project_initial_web(text, p, CATALOG, projector)
        for k, expected in expected_answers.items():
            assert projected["inferred_answers"].get(k) == expected, (title, projected)
        assert not (hide & set(projected["displayed_tool_ids"])), (title, projected)
        assert show <= set(projected["displayed_tool_ids"]), (title, projected)
        enriched = enrich_projection(projected, text, CATALOG, projector)
        assert enriched["displayed_tool_ids"] == projected["displayed_tool_ids"]
        print("PASS: web projector", title)

    print("PASS: STEP 33-2 24 development regression checks (mocked classifier)")


if __name__ == "__main__":
    main()
