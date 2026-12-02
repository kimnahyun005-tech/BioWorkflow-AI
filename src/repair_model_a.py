
from pathlib import Path
import sys
import __main__
import joblib

BASE = Path(__file__).resolve().parent.parent

# 프로젝트 최상위 폴더를 import 경로에 추가
sys.path.insert(0, str(BASE))

from src.tokenizer_utils import tokenize

# 기존 모델이 참조하는 __main__.tokenize 연결
__main__.tokenize = tokenize

MODEL_DIR = BASE / "models"

files = [
    ("model_A_type.joblib", "model_A_type_fixed.joblib"),
    ("model_A_intent.joblib", "model_A_intent_fixed.joblib")
]

# 원본 모델과 기존 수정본 보호
for source_name, output_name in files:
    source = MODEL_DIR / source_name
    output = MODEL_DIR / output_name

    if not source.exists():
        raise FileNotFoundError(f"원본 모델 없음: {source}")

    if output.exists():
        raise FileExistsError(f"출력 파일 이미 존재: {output}")

for source_name, output_name in files:
    source = MODEL_DIR / source_name
    output = MODEL_DIR / output_name

    # 직접 학습·저장한 신뢰할 수 있는 모델만 로드
    model = joblib.load(source)

    # tokenizer를 독립 모듈의 함수로 변경
    model.named_steps["tfidf"].tokenizer = tokenize

    # 기존 학습된 가중치와 어휘는 유지
    joblib.dump(model, output)

    print(f"수정 완료: {output.name}")

print("\n모델 A 저장 구조 수정 완료!")
print("기존 원본 모델은 그대로 보존됨.")
