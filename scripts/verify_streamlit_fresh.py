"""Fresh-clone smoke test: model inference + Streamlit app execution.
Run from any cwd: python scripts/verify_streamlit_fresh.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from workflow_engine import load_resources, predict_request

catalog, type_model, intent_model, encoder = load_resources()
text = "암 조직과 정상 조직에서 발현이 다른 유전자를 찾고 싶어"
result = predict_request(text, type_model, intent_model, encoder)
assert result["request_type"] in {
    "SPECIFIC_TASK", "BROAD_GOAL", "NEEDS_CLARIFICATION", "OUT_OF_SCOPE"
}, result
assert 0 <= result["type_confidence"] <= 1
assert set(result["intent_labels"]).issubset(set(catalog["intents"])), result
print("[1/2] Model C + workflow_engine 추론 성공:", result["request_type"], result["intent_labels"])

from streamlit.testing.v1 import AppTest
app = AppTest.from_file(str(SRC / "app.py")).run(timeout=90)
if len(app.exception):
    for item in app.exception:
        print("Streamlit exception:", str(item.message))
    raise SystemExit("Streamlit AppTest 실패")
print("[2/2] Streamlit AppTest 페이지 로드 및 초기 실행 성공")
