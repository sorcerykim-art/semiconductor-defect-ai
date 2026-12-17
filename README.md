# Semiconductor Defect Prediction & Fab Alarm AI Pipeline

반도체 공정 센서 데이터(UCI SECOM)와 웨이퍼 맵 이미지(Kaggle WM-811K)를 결합해 불량을 탐지하고,
LLM 기반 공정 알람 요약 리포트를 생성하는 3단계 AI 파이프라인입니다.

현재 Stage 1·2 모델 개발 완료, Stage 3 리포트 연동 및 코드 정리 진행 중입니다.

## 진행 현황

| Stage | 주제 | 데이터 | 상태 |
|---|---|---|---|
| 1 | 공정 센서 이상 탐지 | UCI SECOM | ✅ 완료 (Model Frozen) |
| 2 | 웨이퍼 맵 불량 패턴 분류 | Kaggle WM-811K | ✅ 완료 |
| 3 | LLM 기반 공정 알람 자동 요약 리포트 | Stage 1·2 결과 | 🚧 진행 중 |

### Stage 1. 공정 센서 이상 탐지 (UCI SECOM) — ✅ 완료 (Model Frozen)

- 1,567행 × 590개 센서(불량률 6.64% 불균형 데이터) 정제 및 FDC 파생 변수(`SPE/Q`, `Hotelling T²`) 적용
- Random Split 기준 `ROC-AUC 0.8126 [95% CI: 0.7177~0.8927]`, `PR-AUC 0.2742`
- Timestamp Drift 검증 및 SHAP 주요 센서 기여도 추출

### Stage 2. 웨이퍼 맵 불량 패턴 분류 (Kaggle WM-811K) — ✅ 완료

- `WaferResNet` (PyTorch, T4 GPU) 기반 9개 웨이퍼 패턴 다중 클래스 분류
- Official Test 기준 `Macro-F1 0.7125`, `Macro Precision 0.7331`, `Accuracy 95.88%`
- 클래스별 Recall: Near-full 0.8865 / Edge-Ring 0.7573 / Edge-Loc 0.6564 / Donut 0.6475 / Scratch 0.5759 / none 98.07%

### Stage 3. LLM 기반 공정 알람 자동 요약 리포트 — 🚧 진행 중

- `google-genai` + Pydantic(`FabAlarmReport`) 구조화 출력으로 Stage 1 SHAP Top 센서와
  Stage 2 웨이퍼 맵 분류 결과를 결합한 현장 알람 요약 리포트 생성 예정
- 전체 실행 노트북(`.ipynb`) 및 성능 시각화 자료 2026-12-18 업로드 예정

## 폴더 구조

```
stage1_secom/        # UCI SECOM 공정 센서 이상 탐지
stage2_wm811k/       # Kaggle WM-811K 웨이퍼 맵 패턴 분류
stage3_llm_report/   # LLM 기반 공정 알람 요약 리포트
```

> 코드·노트북 정리 중입니다. 업로드 전까지 위 폴더는 비어 있으며, 성능 수치는 로컬 실험 기준입니다.

## 데이터 출처

- UCI Machine Learning Repository — SECOM (Semiconductor Manufacturing Process)
- Kaggle — WM-811K Wafer Map (MIR Lab, KAIST)
