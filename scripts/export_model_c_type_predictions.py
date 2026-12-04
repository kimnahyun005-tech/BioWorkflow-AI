"""Export/verify Model C validation request-type predictions without retraining.

Run from any cwd: python scripts/export_model_c_type_predictions.py
Requires existing models/model_C_type.joblib, balanced validation CSV, metrics JSON.
Never overwrites an existing CSV with different content.
"""
from pathlib import Path
import json
import math
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/model_C_type.joblib"
VAL = ROOT / "data/val_balanced.csv"
METRICS = ROOT / "results/model_C_metrics.json"
OUT = ROOT / "results/model_C_type_predictions.csv"
TYPES = ["SPECIFIC_TASK", "BROAD_GOAL", "NEEDS_CLARIFICATION", "OUT_OF_SCOPE"]
COLUMNS = ["id", "text", "request_type", "predicted_type", "type_correct"]


def main():
    for path in (MODEL, VAL, METRICS):
        if not path.is_file():
            raise SystemExit(f"필수 파일 누락: {path}")
    val = pd.read_csv(VAL, dtype=str).fillna("")
    if len(val) != 98:
        raise SystemExit(f"예상 Validation 98개, 실제 {len(val)}개")
    model = joblib.load(MODEL)
    pred = model.predict(val["text"])
    frame = val[["id", "text", "request_type"]].copy()
    frame["predicted_type"] = pred
    frame["type_correct"] = frame["request_type"] == frame["predicted_type"]
    acc = float(accuracy_score(frame["request_type"], pred))
    macro = float(f1_score(frame["request_type"], pred, labels=TYPES, average="macro", zero_division=0))
    recorded = json.loads(METRICS.read_text(encoding="utf-8-sig"))["request_type"]
    if not math.isclose(acc, recorded["accuracy"], abs_tol=1e-12) or not math.isclose(macro, recorded["macro_f1"], abs_tol=1e-12):
        raise SystemExit(f"기존 지표 불일치: 실제 Acc={acc:.6f} Macro-F1={macro:.6f}, 저장={recorded}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        prior = pd.read_csv(OUT, dtype=str).fillna("")
        if list(prior.columns) != COLUMNS or not prior.astype(str).equals(frame.astype(str)):
            raise SystemExit(f"기존 CSV와 불일치하므로 덮어쓰지 않음: {OUT}")
        print(f"기존 CSV 재검증 완료: {OUT}")
    else:
        frame.to_csv(OUT, index=False, encoding="utf-8-sig")
        print(f"CSV 생성: {OUT}")
    print(f"Validation={len(frame)}; Accuracy={acc:.4f}; Macro-F1={macro:.4f}; 정답={frame['type_correct'].sum()}/{len(frame)}")

if __name__ == "__main__":
    main()
