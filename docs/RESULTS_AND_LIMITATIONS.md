# BioWorkflow AI — 검증된 실험 결과와 한계

## 평가 대상 분리

- **Validation**: Train 352문장으로 학습한 A/B/C를 동일한 Validation 98문장(분석 목적의 경우 SPECIFIC_TASK 78문장)에서 비교하였다.
- **최종 신규 평가 최초 1회**: 기존에 사용하지 않은 60문장(분석 목적 지표는 SPECIFIC_TASK 42문장)과 자연어 대화 16시나리오의 저장 결과.
- **개발 회귀 테스트**: 신규 평가 후 발견한 오류를 보정하고 이미 관찰한 문항으로 다시 측정한 결과. 독립 성능으로 주장하지 않음.
- **새 입력 5건**: 기능 시연으로서 평가 점수에 미합산.

## Validation 비교

| 지표 | Model A | Model B | Model C |
|---|---:|---:|---:|
| 요청 유형 Accuracy | 0.9898 | 0.9898 | 1.0000 |
| 요청 유형 Macro-F1 | 0.9706 | 0.9706 | 1.0000 |
| 분석 목적 Macro-F1 | **0.8942** | 0.8794 | **0.9058** |
| 분석 목적 Exact Match | 0.7692 | 0.7308 | 0.7821 |

출처: `results/model_A_metrics.json`, `results/model_B_metrics.json`, `results/model_C_metrics.json`. 원본 학습 코드의 별도 폴더 재실행으로 지표 일치를 확인하였다.

## 최초 신규 평가 — 60문항

| 지표 | A | B | C | 통합 시스템 (C + 규칙) |
|---|---:|---:|---:|---:|
| 요청 유형 Accuracy | 0.7333 | 0.7500 | 0.7333 | **0.8167** |
| 요청 유형 Macro-F1 | 0.3802 | 0.4085 | 0.3350 | **0.6262** |
| 분석 목적 Macro-F1 (42문항) | 0.6062 | 0.6968 | 0.6783 | **0.7941** |
| 분석 목적 Exact Match (42문항) | 15/42 | 21/42 | 20/42 | **25/42** |

| 워크플로/대화 지표 | 최초 결과 |
|---|---:|
| 필수 도구 그룹 UI 표시 | 42/55 |
| 필수 도구 그룹 활성 | 41/55 |
| 분석 목적 연결 충족 | 5/6 |
| 자유형 대화 시나리오 통과 | 10/16 |

출처: `results/step39_summary.json`, `results/step39_classification_60.csv`, `results/step39_workflow_60.csv`, `results/step39_dialogue_16.csv`. 통합 시스템 지표를 모델 C 단독 성능으로 혼동하지 않는다.

## 최초 평가 오류 10건

| 문항 | 정답 | 통합 파이프라인 예측 | 오류 유형 |
|---|---|---|---|
| N001 | DEG | 목적 없음 | 누락 |
| N008 | COEXPRESSION | COEXPRESSION·PPI | PPI 과잉 |
| N013 | COMPOUND_TARGET | COMPOUND_TARGET·DOCKING | DOCKING 과잉 |
| N021 | ENRICHMENT | 목적 없음 | 누락 |
| N025 | DOCKING | DOCKING·STRUCTURE_VIS | 시각화 과잉 |
| N026 | DOCKING (MD 제외) | MD | 부정 문맥 실패 |
| N029 | MD | 목적 없음 | 누락 |
| N046 | BROAD_GOAL | SPECIFIC_TASK / MD | 요청 유형 오분류 |
| N052 | NEEDS_CLARIFICATION | SPECIFIC_TASK / DOCKING·STRUCTURE_VIS | 목적 미정 오분류 |
| N055 | OUT_OF_SCOPE | SPECIFIC_TASK | 지원 범위 오분류 |

원문·전체 분류 결과·오류 유형은 `docs/STEP39_ERROR_CASES_10.csv`를 참조한다.

## 새 입력 5건 시연

`docs/DEMO_5_VERIFIED_SUMMARY.md`와 원본 로그 `docs/DEMO_5_ACTUAL_OUTPUT.md`에 기록하였다. 첫 네 문장은 각각 limma, WGCNA, g:Profiler, AutoDock Vina를 안내하였고, RMSF 요청은 추가 설명 요청만 생성해 도구를 안내하지 못했다. **5건 모두 실행 오류 없음 ≠ 5건 모두 추천 성공**이다.

## 연구 한계

평가셋은 실제 연구자의 자연어 입력을 대표하지 않는다. 사전 작성된 16개 대화는 내부 함수에 대한 시뮬레이션으로 브라우저 사용성 시험과 다르다. 추천 화면의 도구 카드 표시·활성 상태는 실제 도구 실행이나 생물학적 타당성 검증이 아니다. 부정문·미지원 요청·분석 목적 누락 및 과잉 예측이 해결되지 않은 오류로 남는다.
