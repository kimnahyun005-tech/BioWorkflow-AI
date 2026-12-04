# BioWorkflow AI

**한국어 자연어 요청을 분석하여 생물정보학 도구와 순차·병렬 분석 워크플로를 추천하는 NLP 프로젝트**  
건양대학교 인공지능학과 · 딥러닝 자연어처리 프로젝트

## 1. 프로젝트 개요

BioWorkflow AI는 사용자 문장의 **요청 유형(4종)**을 분류하고, 구체적인 요청일 때 **분석 목적(9종, 다중라벨)**을 예측한 뒤, **14종 도구 카탈로그**와 문맥 조건을 이용하여 권장 도구의 역할·입출력·선행 순서·제약 사항을 안내한다. TNBC 연구의 분석 사례를 설계 참고자료로 활용했지만, 해당 사례에 사용된 도구만 반복 추천하는 시스템은 아니다.

- 요청 유형: `SPECIFIC_TASK`, `BROAD_GOAL`, `NEEDS_CLARIFICATION`, `OUT_OF_SCOPE`
- 분석 목적: `DEG`, `COEXPRESSION`, `DISEASE_GENE`, `COMPOUND_TARGET`, `PPI`, `ENRICHMENT`, `DOCKING`, `MD`, `STRUCTURE_VIS`
- 도구: limma, WGCNA, GeneCards, ChEMBL, SwissTargetPrediction, STRING, Cytoscape, CytoNCA, g:Profiler, AutoDock Vina, OpenMM, MDAnalysis, PyMOL, py3Dmol

**서비스 범위:** 생물정보학 분석을 대신 실행하지 않으며, 데이터 종류·생물 종·이미 완료한 작업 등에 따라 도구 사용 절차를 제안한다. 추천 목록의 도구가 모두 실행되었거나 생물학적으로 타당하다는 뜻은 아니다.

## 2. 데이터와 어휘 구축

한국어 생물정보학 분석 요청 **450문장**을 자체 구축하여 요청 유형 및 분석 목적을 주석화하였다. 최종 어휘 구축 파일은 `data/train_balanced.csv`(352문장)와 `data/val_balanced.csv`(98문장)이며, **ID·시나리오 그룹 겹침은 각 0건**으로 검증되었다.

`src/tokenizer_utils.py`의 토큰화는 Unicode NFKC 정규화·소문자화·정규표현식 기반이며, `src/build_vocab.py`는 Train 토큰 빈도만 사용해 `configs/vocab.json`을 만든다. 빈도 내림차순, 동일 빈도에서는 사전순으로 ID를 부여하고 `<PAD>`=0, `<UNK>`=1을 사용한다.

| 검증 항목 | 결과 |
|---|---:|
| 어휘 크기 | **481개**, 모든 토큰 ID 재구성 결과와 일치 |
| Train OOV | **0/3,327 (0%)** |
| Validation OOV | **100/912 (10.96%)** |
| OOV 포함 Validation 문장 | **58/98** |

**실제 문장 → 토큰 → ID 예시 (Validation)**

| ID | 원문 | 토큰 → 정수 ID |
|---|---|---|
| Q001 | 암 조직과 정상 조직의 유전자 발현 차이를 알고 싶어 | 암(102), 조직과(165), 정상(164), 조직의(166), 유전자(5), 발현(40), 차이를(227), 알고(151), 싶어(2) |
| Q006 | 이 유전자들이 어떤 신호 전달 경로와 관련 있는지 알고 싶어 | 이(158), 유전자들이(417), 어떤(3), 신호(392), 전달(1), 경로와(1), 관련(15), 있는지(1), 알고(151), 싶어(2) |
| Q023 | 정상 세포와 암세포에서 차등발현 유전자를 검출하고 싶어 | 정상(164), 세포와(1), 암세포에서(1), 차등발현(44), 유전자를(94), 검출하고(181), 싶어(2) |

검증은 최종 제출용 `vocab.json`·토크나이저·balanced 분할 파일을 이용한 재계산이다. `data/train.csv`와 `data/val.csv`는 **다른 분할**이며 위 OOV 값의 기준이 아니다.

## 3. 모델과 추천 구조

| 구성 | 역할 |
|---|---|
| Model A | **단어 1-gram TF-IDF + Logistic Regression** 기준선 |
| Model B | **문자 2~4-gram TF-IDF + 동일 Logistic Regression** |
| Model C | Model B와 동일한 특징·분류기를 유지하고 **Train 데이터만 351건 증강**(띄어쓰기 제거 219건·글자 교환 132건; 총 학습 문장 703건) |
| 최종 통합 시스템 | Model C + 분석 목적 후처리 + 요청 유형/완료 작업/데이터 보유 상태 처리 + 도구 카탈로그 |

학습 스크립트: `src/train_model_a.py`, `src/train_model_b.py`, `src/train_model_c.py`. 평가·규칙 코드는 `src/evaluate_*.py`, `src/intent_rules.py`, `src/intent_refinement_step33_2.py`, `src/scope_guard.py`, `src/step36_semantic_cues.py`, `src/step37_request_type.py`, `src/step38_context_hints.py` 등으로 구분된다.

**실험 구분:** A/B/C 학습 모델 간 비교와 C에 규칙을 추가한 통합 시스템 비교는 별도 조건이다. 원본 스크립트 재실행으로 A→B 특징 표현 방식만 변경, B→C 증강 적용 여부만 변경됨을 확인하였으며, 규칙 후처리의 향상을 모델 재학습 성능으로 표시하지 않는다.

### 기존 Validation 측정 기록

| 지표 | A | B | C |
|---|---:|---:|---:|
| 요청 유형 Accuracy | 0.9898 | 0.9898 | 1.0000 |
| 분석 목적 Macro-F1 | **0.8942** | 0.8794 | **0.9058** |
| 분석 목적 Exact Match | **0.7692** | 0.7308 | **0.7821** |

이 표는 제출된 A/B/C 학습 스크립트를 **별도 임시 폴더에서 순서대로 재실행**한 결과이다. 저장된 `results/model_A/B/C_metrics.json` 및 분석 목적 예측 CSV를 독립 재집계한 수치와 모두 일치하였다. Model A의 이전 문서 초안 값(0.9022·0.7830)은 현 제출본과 달라 바로잡았다. **아래 최종 신규 홀드아웃 최초 결과와는 다른 평가셋**이다.

## 4. 최초 신규 홀드아웃 평가 (60문장)

최종 동결된 A/B/C와 규칙 기반 통합 시스템을 **신규 60문장**(구체적 분석 요청 42문장 포함)에서 비교했다. 아래 수치는 첫 평가에서 저장한 `step39_classification_60.csv`와 `step39_summary.json`으로 재계산해 일치함을 확인하였다.

| 평가 지표 | Model A | Model B | Model C | 최종 통합 시스템 |
|---|---:|---:|---:|---:|
| 요청 유형 Accuracy | 0.7333 | 0.7500 | 0.7333 | **0.8167** |
| 요청 유형 Macro-F1 | 0.3802 | 0.4085 | 0.3350 | **0.6262** |
| 분석 목적 Macro-F1 (42개 구체적 요청) | 0.6062 | 0.6968 | 0.6783 | **0.7941** |
| 분석 목적 Exact Match | 15/42 | 21/42 | 20/42 | **25/42** |

추가 초기 워크플로 지표: 필수 도구 그룹 **표시 42/55**, 활성화 **41/55**, 필수 분석 목적 연결 **5/6**, 자유형 자연어 시뮬레이션 **10/16 통과**. 여기서 표시·활성화는 UI 상태의 *대리 지표*일 뿐 외부 도구 실행 성공률을 뜻하지 않는다.

**연구 무결성:** 기존 신규 테스트(64문항·60문항)의 실패 사례를 관찰한 뒤 수정한 규칙을 같은 문항에 다시 적용한 높은 개발 회귀 수치는 별도의 독립 성능으로 주장하지 않는다. 최초 평가 수치와 후속 수정 기록을 구분한다.

## 5. 오류 분석과 시스템 한계

실제 첫 평가에서 분석 목적 **누락**(N001 DEG, N021 ENRICHMENT, N029 MD), **과잉 예측**(N008의 PPI, N013의 DOCKING, N025의 STRUCTURE_VIS), **부정문 무시**(N026: MD 제외), 요청 유형 **오분류**(N046·N052·N055) 등을 확인하였다. 자세한 정답·예측·오류 유형 10건은 [`docs/STEP39_ERROR_CASES_10.csv`](docs/STEP39_ERROR_CASES_10.csv)를 참고한다.

평가셋은 자체 작성·검토한 문장으로 실제 연구자 입력을 대표한다고 보장할 수 없다. 16개 자연어 대화는 미리 작성한 문장으로 내부 함수를 시뮬레이션한 결과이며, 브라우저 사용자 연구나 도구 실행 시험이 아니다.

## 6. 설치 및 실행

Python 3.11 계열에서 프로젝트 루트 기준으로 실행한다.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
python -m streamlit run .\src\app.py
```

CLI 예시:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\src\workflow_engine.py --text "암 조직과 정상 조직에서 발현이 다른 유전자를 찾고 싶어"
```

실행 시 `models/model_C_type.joblib`, `models/model_C_intent.joblib`, `models/model_C_labels.joblib` 등의 **로컬 학습 모델 파일이 필요**하다. 대용량 직렬화 모델은 저장소에 포함하지 않았다. GitHub에는 이미 `results/model_*_metrics.json`이 포함되어 있어 원래 학습 스크립트를 바로 실행하면 기존 결과 보호 검사에 의해 중단될 수 있다. 이를 피하려면 **분리된 임시 폴더에서 A→B→C를 차례대로 재학습하고 가중치만 `models/`에 복사하는 도우미**를 사용한다.

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\scripts\retrain_models_for_submission.py
```

기존 모델 파일을 덮어쓰지 않도록 보호하며, 실험 지표가 저장된 결과와 동일한지 대조한다. 신뢰할 수 없는 출처의 `joblib` 파일은 로드하지 않는다.

새 입력 5건 시연:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python .\scripts\run_demo_5.py
```

실제 출력의 **읽기 쉬운 검증 요약**은 [`docs/DEMO_5_VERIFIED_SUMMARY.md`](docs/DEMO_5_VERIFIED_SUMMARY.md)에서 볼 수 있다. 기존 [`docs/DEMO_5_ACTUAL_OUTPUT.md`](docs/DEMO_5_ACTUAL_OUTPUT.md)에는 한글 로그 인코딩 손상(치환 문자)이 있으므로 이를 그대로 완전한 결과라고 해석하면 안 된다. 5건 모두 프로세스 예외 없이 종료됐지만, **4건에서만 도구가 제시되었고 MD/RMSF 사례는 목적 미확정으로 추가 설명을 요청**했다. 새 입력 5건은 테스트 점수에 합산하지 않는다.

## 7. 재현 자료·구현 이력

- `src/` — 전처리, 모델 학습 A/B/C, 평가, 규칙 후처리, 워크플로 엔진, Streamlit 웹
- `configs/` — 요청 유형·분석 목적 레이블, `vocab.json`, 도구 카탈로그
- `data/` — Train·Validation 데이터, 최초 신규 평가 문항
- `results/` — 모델 비교와 오류 분석의 선별 결과
- `docs/` — 5개 시연 결과, 실패 10건 분석, 결과와 한계
- `changes.md` — 직접 구현·변경 사항, 외부 자료 참고 및 AI 사용 기록

제출 자료: **[GitHub 저장소](https://github.com/kimnahyun005-tech/BioWorkflow-AI)** 및 별도 **4~6페이지 PDF 보고서**. Private 저장소라면 담당 교수 계정에 열람 권한을 부여해야 한다.
