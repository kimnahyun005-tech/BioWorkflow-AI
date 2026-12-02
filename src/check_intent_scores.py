
from pathlib import Path
import joblib

BASE = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE / "models" / "model_C_intent.joblib"
LABEL_FILE = BASE / "models" / "model_C_labels.joblib"

model = joblib.load(MODEL_FILE)
labels = joblib.load(LABEL_FILE)

test_sentences = [
    "차등발현 유전자를 찾고 단백질 상호작용 네트워크도 분석하고 싶어",
    "약물 표적을 찾고 분자 도킹을 진행한 다음 분자동역학 분석도 하고 싶어"
]

for idx, text in enumerate(test_sentences, start=1):

    probabilities = model.predict_proba([text])[0]

    scores = sorted(
        zip(labels.classes_, probabilities),
        key=lambda x: x[1],
        reverse=True
    )

    print(f"\n========== 테스트 {idx} ==========")
    print("입력:", text)

    print("\n[전체 9개 라벨 예측 점수]")

    for label, probability in scores:
        status = (
            "선택"
            if probability >= 0.5
            else "미선택"
        )

        print(
            f"{label:<18} "
            f"{probability:.4f} "
            f"[{status}]"
        )

    print("================================")
