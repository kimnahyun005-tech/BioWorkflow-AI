#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BioWorkflow AI 50-case independent evaluation.

Run from DNLP_Bio_Tool root:
  python src/evaluate_independent_50.py --input data/independent_test_50_최종검토용_수정.xlsx

This evaluates request-type and intent labels automatically.  Tool/workflow
columns are exported for manual inspection: they are NOT automatic tool-F1.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

LABELS = [
    "DEG", "COEXPRESSION", "DISEASE_GENE", "COMPOUND_TARGET", "PPI",
    "ENRICHMENT", "DOCKING", "MD", "STRUCTURE_VIS",
]
TYPES = ["SPECIFIC_TASK", "BROAD_GOAL", "NEEDS_CLARIFICATION", "OUT_OF_SCOPE"]
MODEL_FILES = {
    "A": ("model_A_type_fixed.joblib", "model_A_intent_fixed.joblib", "model_A_labels.joblib"),
    "B": ("model_B_type.joblib", "model_B_intent.joblib", "model_B_labels.joblib"),
    "C": ("model_C_type.joblib", "model_C_intent.joblib", "model_C_labels.joblib"),
}


def split_labels(value):
    return sorted({s.strip() for s in str(value or "").split("|") if s.strip()})


def load_table(path: Path, sheet_name="independent_test"):
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if path.suffix.lower() == ".xlsx":
        try:
            import pandas as pd
        except ImportError as exc:
            raise SystemExit("엑셀 읽기에 pandas, openpyxl이 필요합니다. pip install pandas openpyxl") from exc
        try:
            frame = pd.read_excel(path, sheet_name=sheet_name, dtype=str).fillna("")
        except ImportError as exc:
            raise SystemExit("엑셀 읽기에 openpyxl이 필요합니다. pip install openpyxl") from exc
        return frame.to_dict(orient="records")
    raise SystemExit("--input은 .xlsx 또는 .csv만 지원합니다.")


def check_gold(rows, require_approved=False):
    required_cols = {"id", "text", "request_type", "intent_labels", "review_status"}
    if not rows or not required_cols.issubset(rows[0].keys()):
        raise SystemExit(f"입력 열이 부족합니다: {sorted(required_cols)}")
    if len(rows) != 50:
        raise SystemExit(f"50개를 기대했지만 {len(rows)}개가 있습니다.")
    ids = [str(r["id"]).strip() for r in rows]
    if ids != [f"T{i:03d}" for i in range(1, 51)]:
        raise SystemExit("id는 T001~T050 순서여야 합니다. 중복/누락을 확인하십시오.")
    statuses = Counter(str(r.get("review_status", "")).strip().lower() for r in rows)
    for row in rows:
        rid = row["id"]
        if not str(row["text"]).strip():
            raise SystemExit(f"{rid}: text가 비어 있습니다.")
        if row["request_type"] not in TYPES:
            raise SystemExit(f"{rid}: 지원하지 않는 요청 유형 {row['request_type']!r}")
        labels = split_labels(row["intent_labels"])
        if any(label not in LABELS for label in labels):
            raise SystemExit(f"{rid}: 지원하지 않는 분석 목적 라벨 {labels}")
        if row["request_type"] == "SPECIFIC_TASK" and not labels:
            raise SystemExit(f"{rid}: SPECIFIC_TASK인데 분석 목적이 없습니다.")
        if row["request_type"] != "SPECIFIC_TASK" and labels:
            raise SystemExit(f"{rid}: SPECIFIC_TASK가 아닌데 분석 목적이 있습니다.")
    if require_approved and statuses != {"approved": 50}:
        raise SystemExit(f"최종 평가 중단: 승인되지 않은 문항이 있습니다. {dict(statuses)}")
    return statuses


def get_model_bundle(root: Path):
    missing = []
    for filenames in MODEL_FILES.values():
        missing.extend(str(root / "models" / name) for name in filenames if not (root / "models" / name).exists())
    if missing:
        raise SystemExit("모델 파일이 없습니다. 먼저 모델 저장 경로를 확인하십시오:\n" + "\n".join(missing))
    try:
        import joblib
    except ImportError as exc:
        raise SystemExit("joblib가 없습니다. 현재 dnlp_tools 환경에서 실행하십시오.") from exc
    return {name: tuple(joblib.load(root / "models" / fname) for fname in filenames)
            for name, filenames in MODEL_FILES.items()}


def score_predictions(rows, predictions):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    gold_types = [r["request_type"] for r in rows]
    gold_indices = [i for i, r in enumerate(rows) if r["request_type"] == "SPECIFIC_TASK"]
    y_gold = np.array([[int(label in split_labels(rows[i]["intent_labels"])) for label in LABELS]
                       for i in gold_indices], dtype=int)
    metrics = {}
    for model_name, pred in predictions.items():
        types = [p["request_type"] for p in pred]
        pred_y = np.array([[int(label in p["intent_labels"]) for label in LABELS]
                           for p in [pred[i] for i in gold_indices]], dtype=int)
        exact = float((y_gold == pred_y).all(axis=1).mean())
        metrics[model_name] = {
            "request_type": {
                "n": len(rows),
                "accuracy": float(accuracy_score(gold_types, types)),
                "macro_f1": float(f1_score(gold_types, types, labels=TYPES, average="macro", zero_division=0)),
                "correct": sum(a == b for a, b in zip(gold_types, types)),
            },
            "intent_specific_only": {
                "n": len(gold_indices),
                "micro_precision": float(precision_score(y_gold, pred_y, average="micro", zero_division=0)),
                "micro_recall": float(recall_score(y_gold, pred_y, average="micro", zero_division=0)),
                "micro_f1": float(f1_score(y_gold, pred_y, average="micro", zero_division=0)),
                "macro_f1": float(f1_score(y_gold, pred_y, average="macro", zero_division=0)),
                "exact_match": exact,
                "exact_correct": int(round(exact * len(gold_indices))),
                "per_label_f1": {label: float(f1_score(y_gold[:, j], pred_y[:, j], zero_division=0))
                                 for j, label in enumerate(LABELS)},
            },
            "clarification_flags": sum(bool(p.get("needs_clarification")) for p in pred),
        }
    return metrics


def catalog_candidates(labels, catalog, order_intents):
    """Catalog alternatives, NOT actual selected tools or executed steps."""
    if not labels or not catalog:
        return ""
    try:
        ordered = order_intents(labels, catalog)
    except Exception:
        ordered = labels
    parts = []
    for label in ordered:
        if label not in catalog.get("intents", {}):
            continue
        for step in catalog["intents"][label].get("workflow_steps", []):
            ids = "/".join(step.get("tool_ids", []))
            parts.append(f"{label}:{step.get('title', '')}={ids}({'기본' if step.get('required') else '조건부'})")
    return " ; ".join(parts)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    assert split_labels("PPI|DEG|PPI") == ["DEG", "PPI"]
    fake_rows = [{"id": f"T{i:03d}", "text": "테스트", "request_type": "SPECIFIC_TASK",
                  "intent_labels": "PPI", "review_status": "approved"} for i in range(1, 51)]
    check_gold(fake_rows, require_approved=True)
    fake_pred = {"C": [{"request_type": "SPECIFIC_TASK", "intent_labels": ["PPI"]} for _ in fake_rows]}
    result = score_predictions(fake_rows, fake_pred)["C"]
    assert result["request_type"]["accuracy"] == 1.0
    assert result["intent_specific_only"]["exact_match"] == 1.0
    print("SELF-TEST PASS: 50행 검증, 요청 유형 및 다중 라벨 지표 계산")


def main():
    parser = argparse.ArgumentParser(description="BioWorkflow AI 독립 테스트 50문장 일괄 평가")
    parser.add_argument("--input", type=Path, help="골드셋 .xlsx 또는 .csv 경로")
    parser.add_argument("--outdir", type=Path, default=Path("results/independent_eval"))
    parser.add_argument("--require-approved", action="store_true", help="모든 문항 approved일 때만 최종 평가")
    parser.add_argument("--self-test", action="store_true", help="모델 없이 평가 코드 내부만 검증")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.input:
        parser.error("--input 경로를 지정하십시오.")

    src = Path(__file__).resolve().parent
    root = src.parent
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(src))
    test_path = args.input.resolve()
    rows = load_table(test_path)
    statuses = check_gold(rows, require_approved=args.require_approved)
    is_approved = statuses == {"approved": 50}
    if not is_approved:
        print("[경고] 검토 승인 전 초안 평가입니다. 공식 독립 테스트 성능으로 발표하지 마십시오.")
        print("현재 검토 상태:", dict(statuses))

    try:
        from workflow_engine import predict_request, order_intents
        from intent_rules import refine_intents
    except Exception as exc:
        raise SystemExit("src/workflow_engine.py 및 src/intent_rules.py를 프로젝트에서 찾거나 불러오지 못했습니다: " + str(exc)) from exc
    bundles = get_model_bundle(root)
    predictions = {name: [] for name in ["A", "B", "C", "C_plus_rules"]}
    for n, row in enumerate(rows, start=1):
        sentence = str(row["text"]).strip()
        raw_c = None
        for name in ["A", "B", "C"]:
            raw = predict_request(sentence, *bundles[name])
            p = {
                "request_type": str(raw.get("request_type", "")),
                "type_confidence": float(raw.get("type_confidence", 0.0)),
                "intent_labels": sorted(set(raw.get("intent_labels", []))),
                "intent_scores": raw.get("intent_scores", {}),
                "needs_clarification": False,
                "rule_added": [],
            }
            predictions[name].append(p)
            if name == "C":
                raw_c = raw
        assert raw_c is not None
        corrected = refine_intents(sentence, raw_c)
        clarification = bool(corrected.get("needs_clarification", False))
        predictions["C_plus_rules"].append({
            "request_type": str(corrected.get("request_type", "")),
            "type_confidence": float(corrected.get("type_confidence", 0.0)),
            "intent_labels": ([] if clarification else sorted(set(corrected.get("intent_labels", [])))),
            "intent_scores": corrected.get("intent_scores", {}),
            "needs_clarification": clarification,
            "rule_added": corrected.get("rule_added", []),
            "completed_intents": corrected.get("completed_intents", []),
            "excluded_intents": corrected.get("excluded_intents", []),
        })
        print(f"[{n:02d}/50] {row['id']}", end="\r" if n < 50 else "\n", flush=True)

    metrics = score_predictions(rows, predictions)
    catalog_file = root / "configs" / "tool_catalog.json"
    catalog = json.loads(catalog_file.read_text(encoding="utf-8")) if catalog_file.is_file() else None

    report_rows = []
    for i, row in enumerate(rows):
        gold_intents = split_labels(row["intent_labels"])
        rec = {
            "id": row["id"], "text": row["text"],
            "review_status": row["review_status"], "gold_request_type": row["request_type"],
            "gold_intents": "|".join(gold_intents),
            "gold_expected_steps": row.get("expected_steps", ""),
            "gold_expected_tools": row.get("expected_tools", ""),
            "gold_required_inputs": row.get("required_inputs", ""),
            "gold_excluded_steps": row.get("excluded_steps", ""),
            "gold_workflow_notes": row.get("workflow_notes", ""),
        }
        for name in predictions:
            p = predictions[name][i]
            rec[f"{name}_type"] = p["request_type"]
            rec[f"{name}_type_correct"] = int(p["request_type"] == row["request_type"])
            rec[f"{name}_intents"] = "|".join(p["intent_labels"])
            rec[f"{name}_intents_exact"] = (int(set(p["intent_labels"]) == set(gold_intents))
                                           if row["request_type"] == "SPECIFIC_TASK" else "")
        cp = predictions["C_plus_rules"][i]
        rec["C_plus_rules_added"] = "|".join(cp.get("rule_added", []))
        rec["C_plus_rules_needs_clarification"] = int(cp["needs_clarification"])
        rec["C_plus_rules_completed"] = "|".join(cp.get("completed_intents", []))
        rec["C_plus_rules_excluded"] = "|".join(cp.get("excluded_intents", []))
        rec["catalog_tool_candidates_NOT_actual_output"] = catalog_candidates(
            cp["intent_labels"] if cp["request_type"] == "SPECIFIC_TASK" else [], catalog, order_intents)
        rec["manual_tool_selection_check"] = ""
        rec["manual_order_check"] = ""
        rec["manual_excluded_step_check"] = ""
        rec["manual_input_conditions_check"] = ""
        report_rows.append(rec)

    args.outdir.mkdir(parents=True, exist_ok=True)
    output = {
        "evaluation_status": "APPROVED" if is_approved else "DRAFT_NOT_FINAL",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "gold_file": str(test_path),
        "status_counts": dict(statuses),
        "note": "모델 분류 성능만 자동 평가. 도구/실행순서/후속질문은 현재 자동 점수 아님. 카탈로그 도구 후보는 실제 앱 출력과 다름.",
        "results": metrics,
    }
    (args.outdir / "independent_metrics.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(args.outdir / "independent_predictions_50.csv", report_rows)
    write_csv(args.outdir / "workflow_manual_review_50.csv", [
        {k: v for k, v in row.items() if k in (
            "id", "text", "gold_expected_steps", "gold_expected_tools", "gold_required_inputs",
            "gold_excluded_steps", "gold_workflow_notes", "C_plus_rules_intents",
            "catalog_tool_candidates_NOT_actual_output", "manual_tool_selection_check", "manual_order_check",
            "manual_excluded_step_check", "manual_input_conditions_check")}
        for row in report_rows
    ])

    print("\n=== 50문장 자동 분류 평가 ===")
    print("상태:", output["evaluation_status"], " | 승인:", statuses.get("approved", 0), "/50")
    print("분석 목적은 SPECIFIC_TASK 37문장에 대해서만 집계합니다.")
    print(f"{'MODEL':15} {'TYPE_ACC':>9} {'TYPE_MACRO_F1':>14} {'INTENT_MICRO_F1':>16} {'INTENT_MACRO_F1':>16} {'EXACT':>9}")
    for name, m in metrics.items():
        t, it = m["request_type"], m["intent_specific_only"]
        print(f"{name:15} {t['accuracy']:9.4f} {t['macro_f1']:14.4f} {it['micro_f1']:16.4f} {it['macro_f1']:16.4f} {it['exact_match']:9.4f}")
    print("\n결과:", args.outdir.resolve())
    print("- independent_metrics.json: 수치 (요청 유형 50 / 분석 목적 37)")
    print("- independent_predictions_50.csv: 모델별 50건 예측 및 정답 비교")
    print("- workflow_manual_review_50.csv: 도구·순서·입력·제외 조건 확인용 (미채점)")
    if not is_approved:
        print("주의: pending이 남아 있으므로 최종 성능으로 사용하지 마십시오.")


if __name__ == "__main__":
    main()
