# BioWorkflow AI

**자연어 기반 생물정보학 분석 목적 분류 및 도구 워크플로 추천**  
건양대학교 인공지능학과 · 딥러닝 자연어처리 프로젝트

> **제출 전 확인:** 이 README는 STEP 38 시점의 공유 코드와 실험 기록을 바탕으로 만든 **제출 초안**이다. 개인 PC의 학습 코드, 실제 데이터 저장 경로 및 실행 환경은 아직 전체 검증되지 않았으므로 아래 `[확인]` 표시를 최종 점검해야 한다.

## 1. 프로젝트 개요

사용자가 자연어로 분석 목표를 입력하면 (1) 요청 유형을 분류하고 (2) 지원하는 분석 목적을 다중 라벨로 예측한 뒤 (3) 도구 카탈로그에서 단계별 도구와 선택 이유·입출력·제약을 안내한다. 필요할 때 추가 질문으로 입력 데이터와 수행 범위를 확인한다.

TNBC 연구 사례를 **참고**했지만, 특정 논문에 사용된 도구만 기계적으로 제시하는 시스템은 아니다. 9개 분석 목적별로 별도로 구성한 확장형 도구 카탈로그를 사용한다.

### 요청 유형
- `SPECIFIC_TASK`: 수행할 분석 작업이 구체적임
- `BROAD_GOAL`: 연구 목표는 있으나 분석 절차가 확정되지 않음
- `NEEDS_CLARIFICATION`: 요청을 해석하기 위한 추가 정보가 필요함
- `OUT_OF_SCOPE`: 지원 분석 범위 밖의 작업

### 지원 분석 목적 (9개)
`DEG`, `COEXPRESSION`, `DISEASE_GENE`, `COMPOUND_TARGET`, `PPI`, `ENRICHMENT`, `DOCKING`, `MD`, `STRUCTURE_VIS`

### 등록된 주요 도구 (14개)
limma, WGCNA, GeneCards, ChEMBL, SwissTargetPrediction, STRING, Cytoscape, CytoNCA, g:Profiler, AutoDock Vina, OpenMM, MDAnalysis, PyMOL, py3Dmol

> 도구 추천은 **분석 워크플로 안내**이며, 도구를 직접 실행해 결과를 산출하는 서비스가 아니다. 도구 적용 가능성은 생물 종·입력 포맷·데이터 품질 등 조건에 따라 달라진다.

## 2. 문제 정의 및 데이터

- NLP 과제 1: 4개 요청 유형에 대한 단일 라벨 분류
- NLP 과제 2: 9개 분석 목적에 대한 다중 라벨 분류
- 응용: 규칙 기반 상태 해석 + 도구 카탈로그 기반 단계적 추천
- 학습 데이터: 자체 구축한 한국어 생물정보학 자연어 요청 450문장
- 보고된 Train/Validation 분할: 352 / 98문장 (분할·시나리오 누출 여부는 데이터 처리 코드로 확인)
- 별도의 신규 입력으로 일반화 및 대화 실패 사례를 분석함

**[확인]** 원시 데이터 출처, 수작업 라벨 기준, 중복 처리, 시나리오 그룹 분리 방법, 학습/평가 스크립트 경로를 확정해서 명시한다. 자체 작성한 평가 문항은 문항 출처 및 정답 검토 상태와 함께 공개한다.

## 3. 어휘 구축 · 입력 표현

**[확인 필수]** 실제 학습 코드와 `vocab.json`의 위치, tokenizer, 최소 빈도, UNK 처리, 입력 문장→토큰→ID 예시 3개, Validation OOV 계산 방법을 작성한다. TF-IDF를 사용한 모델의 경우 IDF는 Train에만 적합(fit)되어야 한다.

> 이전 연구 기록의 어휘 크기 481, Validation OOV 100/912 (10.96%)는 제출 전 실제 결과 파일과 다시 대조해야 한다.

## 4. 모델 비교 (A/B/C)

- Model A: [확인 — 실제 기준선/특징 및 학습 방식]
- Model B: [확인 — A와 비교하여 달라진 설정]
- Model C: [확인 — B 대비 변경한 **한 가지 요인(one factor)** 와 나머지 고정 조건]
- Train/Validation/Test 역할을 구분하고 모델 비교 표에 동일 분할·동일 지표를 제시한다.

**[중요]** 결과를 보고 추가한 워크플로 후처리 규칙은 학습 모델 자체의 향상으로 표현하지 않는다. `모델 분류 성능`과 `후처리 포함 시스템 성능`을 별도 표로 보고한다.

상세 표와 검토 항목은 [`docs/RESULTS_AND_LIMITATIONS.md`](docs/RESULTS_AND_LIMITATIONS.md)를 참고한다.

## 5. 실행 방법

### 사전 준비
- Python 3.11 계열 (실제로 사용한 환경 기준)
- 의존성: [`requirements.txt`](requirements.txt)
- `configs/tool_catalog.json` 및 학습된 모델 파일 필요

```powershell
# 프로젝트 루트에서
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
python -m streamlit run .\src\app.py
```

CLI로 기본 동작 확인:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\src\workflow_engine.py --text "암 조직과 정상 조직에서 발현이 다른 유전자를 찾고 싶어"
```

### 모델 준비
실행 코드는 아래 파일을 찾는다.

- `models/model_C_type.joblib`
- `models/model_C_intent.joblib`
- `models/model_C_labels.joblib`

**[확인 필수]** 대용량 모델을 GitHub에 올리지 않는 대신 모델 재학습 명령 또는 허용된 외부 다운로드 경로를 반드시 기재한다. 해당 재현 경로가 없다면 저장소 클론만으로 웹 시연이 불가능하다. `joblib` 모델은 신뢰할 수 있는 출처의 파일만 로드한다.

## 6. 평가 및 결과 해석

- Model A/B/C 비교: **검증(Validation)** 기준으로 원본 실험표 작성 필요
- STEP 39 첫 평가(신규 60문장, 자유형 대화 16건) 결과: 아래 참조

| 대상 | 최초 평가 결과 |
|---|---:|
| 요청 유형 Accuracy (Model C 포함 전체 파이프라인) | 49/60 = 81.7% |
| 분석 목적 Macro-F1 | 0.7941 |
| SPECIFIC_TASK 목적 Exact Match | 25/42 |
| 필수 도구 그룹 화면 표시 | 42/55 |
| 필수 도구 그룹 활성 | 41/55 |
| 자유형 대화 시나리오 PASS | 10/16 |

**연구 무결성 주의:** STEP 35·39 데이터를 확인한 뒤 오류 수정 규칙을 개발했으므로, 후속 STEP 36~38의 100% 회귀 수치는 독립 일반화 성능이 아니다. 최초 평가 수치를 보존하고, 최초 평가 이후의 수정을 구별해서 기술한다.

## 7. 오류 분석 및 한계

오류 유형 예시: 분석 목적 누락, 요청하지 않은 분석 목적 추가, 완료된 작업 재추천, 데이터 보유 여부 재질문, 구체적 요청·광범위 연구 목표·지원 범위 밖 요청의 혼동, 후보 도구와 최종 활성 도구의 혼동. 정답·예측·추정 원인·개선 방향을 사례별로 제시한다.

평가에서 PASS는 실제 생물정보학 도구 실행 성공이나 자유로운 모든 대화에 대한 정확도를 뜻하지 않는다. 실제 최초 평가에서 추린 오류 10개는 [`docs/STEP39_ERROR_CASES_10.csv`](docs/STEP39_ERROR_CASES_10.csv)를 참고한다. 새로운 입력 5개는 `python .\scripts\run_demo_5.py`로 직접 실행해 `docs/DEMO_5_ACTUAL_OUTPUT.md`에 기록한다(테스트 점수 제외).

## 8. 프로젝트 구조 (제출용 최소 예시)

```text
BioWorkflowAI/
├─ src/                 # 전처리·학습·평가·예측·웹 코드
│  ├─ app.py
│  └─ workflow_engine.py
├─ configs/
│  └─ tool_catalog.json
├─ data/                # 공개 가능한 학습/예시 데이터·설명만
├─ docs/                # 비교표·오류 분석·재현 설명
├─ scripts/             # 제출 전 검사 등
├─ README.md
├─ changes.md
├─ requirements.txt
└─ .gitignore
```

## 9. 참고 및 기여

- 사용한 주요 공개 데이터/문헌·외부 도구 공식 문서의 정확한 URL과 접근일을 추가한다.
- 직접 구현한 기능, 참고 코드, AI 도구 사용 범위는 [`changes.md`](changes.md)에 기재한다.
- **[확인]** 개인/팀 프로젝트 여부와 팀원별 역할을 실제 사실대로 작성한다.
