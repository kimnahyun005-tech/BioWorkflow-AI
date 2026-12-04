# BioWorkflow AI — 구현·수정 이력 및 AI 사용 기록

## 과제 범위 및 주요 구현

본 프로젝트는 한국어 자연어 요청에서 4개 요청 유형과 9개 생물정보학 분석 목적(다중라벨)을 분류하고, 분석 목적 및 보유 데이터·선행 작업 조건에 맞는 도구 워크플로를 안내한다. 분석 도구를 직접 실행하는 시스템은 아니다.

| 영역 | 구현 및 변경 내용 | 증빙 |
|---|---|---|
| 데이터 구축 | 한국어 요청 450개에 요청 유형·분석 목적을 주석화하고 시나리오 그룹 기준 Train 352 / Validation 98로 분리 | `data/train_balanced.csv`, `data/val_balanced.csv`, `src/split_dataset.py` |
| 어휘 | 정규표현식 토큰화, Train 전용 토큰 빈도·정수 ID 구성, PAD/UNK·OOV 분석 | `src/tokenizer_utils.py`, `src/build_vocab.py`, `configs/vocab.json`, `results/vocab_report.json` |
| Model A | 단어 1-gram TF-IDF + Logistic Regression 기준선 | `src/train_model_a.py`, `results/model_A_metrics.json` |
| Model B | 다른 조건을 유지하고 문자 2~4-gram TF-IDF로 특징 표현 변경 | `src/train_model_b.py`, `results/model_B_metrics.json` |
| Model C | Model B와 동일한 특징·분류기를 유지하고 Train에 띄어쓰기 제거 219개·문자 교환 132개 증강 | `src/train_model_c.py`, `results/model_C_metrics.json` |
| 워크플로 추천 | 9개 목적과 14개 도구 카탈로그, AND/OR·조건부 도구와 선행 단계·완료 상태 반영 | `configs/tool_catalog.json`, `src/workflow_engine.py`, `src/app.py` |
| 규칙 보완 | 목적 누락·과잉, 문장 내 부정 표현, 범위 밖 요청, 완료된 작업 중복 추천 및 추가 질문 조건을 단계적으로 수정 | `src/intent_rules.py`, `src/scope_guard.py`, `src/intent_refinement_step33_2.py`, `src/step36_semantic_cues.py`, `src/step37_request_type.py`, `src/step38_context_hints.py` |
| 평가 | Validation 모델 비교, 60문항 첫 신규 평가, 16개 자연어 대화 시뮬레이션, 오류 10건 및 새 입력 5건 기록 | `src/evaluate_step39_holdout.py`, `results/step39_summary.json`, `docs/STEP39_ERROR_CASES_10.csv`, `docs/DEMO_5_VERIFIED_SUMMARY.md` |

## 실험 조건과 결과 처리 원칙

- Train/Validation 분할과 평가 대상을 공통으로 유지하고 A→B에서는 특징 표현, B→C에서는 Train 증강 여부를 변경하였다.
- Validation은 모델 비교·선택에 사용하였다. 신규 60문항 평가는 최초 측정치를 보존하였다.
- 신규 평가에서 관찰한 실패를 보고 후처리 규칙을 보정한 뒤 같은 문항으로 다시 측정한 수치는 **개발 회귀 테스트**로 분류한다. 새로운 독립 일반화 성능으로 주장하지 않는다.
- 새 입력 5건은 기능 시연이다. 프로그램 예외는 없었지만 실제 추천을 제시한 사례는 4건이며 RMSF 사례는 추가 설명 요청으로 끝났다.

## 외부 라이브러리·연구 참고와 AI 활용

- 사용 기술: Python, scikit-learn(TF-IDF, Logistic Regression, One-vs-Rest, 지표), pandas, NumPy, joblib, Streamlit.
- TNBC 연구의 분석 절차는 문제 정의의 참고 사례로만 사용했으며, 실제 도구 구성은 별도 카탈로그에 정리하였다. 해당 논문의 구체적인 서지 정보는 최종 보고서 또는 별도 참고문헌과 함께 관리한다.
- ChatGPT 등 생성형 AI를 **아이디어 정리, 데이터 문장·규칙·코드 초안 작성 보조, 오류 진단, 평가 스크립트 점검, 결과 해석 및 보고서·README 문장 정리**에 활용하였다. AI 초안의 존재만으로 실험이 검증되었다고 주장하지 않고, 저장된 코드·CSV·JSON 및 재실행 결과를 구분해 기록하였다.
- 과제 제출자는 코드 실행·결과 확인·검증 및 최종 제출 내용에 대한 책임을 진다. 현재 제공된 자료에서 별도 팀원 역할을 확인할 수 없어 팀원별 기여를 임의로 기재하지 않았다.

## 한계

- 평가 문장은 자체 구성·검토 문장으로 실제 연구자 질문의 대표 표본이 아니다.
- 워크플로 점수는 UI 단계의 표시·활성 및 입력 조건 충족에 대한 대리지표이지 실제 생물정보학 분석 실행 성공률이 아니다.
- `results/step39_summary.json`은 최초 동결 평가 기록, `results/model_*_metrics.json`은 Validation 모델 학습 기록이다. 서로 다른 평가 조건의 수치를 혼합하지 않는다.
