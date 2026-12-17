# Semiconductor Defect AI — 인라인 센서 이상탐지, 웨이퍼 맵 결함 분류, LLM 통합 알람

<a href="https://colab.research.google.com/github/sorcerykim-art/semiconductor-defect-ai/blob/main/notebooks/semiconductor_defect_pipeline.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

> UCI SECOM 공정 센서 데이터와 Kaggle WM-811K 웨이퍼 맵을 각각 모델링하고,
> 두 결과를 LLM이 결합해 공정 엔지니어용 알람 리포트로 출력하는 3-Stage 파이프라인입니다.
> **Stage 1 → Stage 2 → Stage 3 전 구간을 실제 데이터로 실행 완료**했고, 각 Stage가 뱉은 결과 JSON을 이 레포에 그대로 보관하고 있습니다.

---

## 1. 무엇을 만든 것인가

반도체 수율 관리는 서로 다른 계층에서 이뤄집니다.

| 계층 | 보는 데이터 | 판단 주체(실무) | 이 프로젝트의 대응 |
|---|---|---|---|
| 인라인 공정 감시 (FDC) | 설비 센서 시계열 | 설비/공정 엔지니어 | **Stage 1** — 불량 확률 + SHAP 원인 신호 |
| EDS / 수율 분석 | 웨이퍼 빈맵 이미지 | 수율 엔지니어 | **Stage 2** — 결함 패턴 9종 분류 |
| 원인 해석과 조치 | 위 두 결과의 결합 | 파트/공정 회의 | **Stage 3** — LLM 통합 알람 리포트 |

즉 "센서가 이상하다"와 "웨이퍼가 이렇게 깨졌다"를 각각 모델로 만들고,
마지막에 **사람이 읽고 바로 움직일 수 있는 한 장**으로 합치는 구조를 끝까지 동작시키는 것이 목표였습니다.

```
UCI SECOM  (1,567 wafer × 590 sensor, 불량 6.64%)
  └─ Stage 1  정상 웨이퍼 기준 FDC 파생변수 + 5-model balanced ensemble + OOF 캘리브레이션
       → 불량 확률 / risk level / SHAP Top-5 센서  ─────┐
                                                        ├─→ Stage 3  Gemini Structured Output
Kaggle WM-811K  (라벨 보유 172,950장, 9클래스)            │      → severity / headline / 원인 분석 /
  └─ Stage 2  WaferResNet (lot-grouped split, 4-way TTA) ┘        권고 조치 3건 / 주의사항
       → 결함 패턴 / 신뢰도 / 불량 다이 비율 ───────────┘
```

---

## 2. 저장소 구조

```
README.md
assets/
  fig1_stage1_roc_pr_tradeoff.png         # Stage 1 ROC / PR / 오경보 예산별 운영점
  fig2_stage1_shap_drift.png              # Stage 1 SHAP 상위 12개 + 시간순 Drift 비교
  fig3_stage2_cm_f1.png                   # Stage 2 혼동행렬 + 클래스별 F1
  fig4_stage2_wafer_gallery.png           # Stage 2 결함 패턴 8종 대표 웨이퍼 맵
notebooks/
  semiconductor_defect_pipeline.ipynb     # Stage 1~3 전체 실행 노트북 (Colab, 실행 출력 포함)
stage1_secom/
  README.md
  stage1_secom_alarms.json                # 알람 페이로드 51건 (HIGH 24 / MEDIUM 27)
stage2_wm811k/
  README.md
  stage2_wm811k_samples.json              # 결함 패턴 8종 대표 샘플 + Official Test Macro-F1
stage3_llm_report/
  README.md
  stage3_alarm_reports.json               # 통합 알람 리포트 3건 (입력 페이로드 포함)
```

* 모델 가중치(`.pt`)와 원본 데이터는 용량 문제로 포함하지 않았습니다. 노트북을 위에서부터 실행하면 동일하게 재생성됩니다.
* 노트북 실행 중 생성된 주요 시각화 4종은 `assets/`에 PNG로 함께 첨부했습니다 (3.7과 4.5).

---

## 3. Stage 1 — UCI SECOM 인라인 센서 불량 예측

### 3.1 데이터

| 항목 | 값 |
|---|---|
| 규모 | 1,567 wafer × 590 sensor |
| 불량 라벨 | 104건 (6.64%) |
| 결측 | 41,951 셀, 결측률 50% 이상 센서 28개 |
| Split | Train 1,253 / Test 314 (stratify, `random_state=42`) |

불량률이 6.64%인 극단 불균형이라 **ROC-AUC 하나로 판단하지 않고**, PR-AUC와 "오경보(FPR) 예산별 Recall"로 운영점을 정하는 방식을 택했습니다.

### 3.2 방법 — 누수 차단을 먼저 고정

1. **Test는 마지막에 한 번만** 사용했습니다. 결측 대치, 센서 선별, 스케일링, 임계값 선택, 앙상블 가중치 모두 Train(또는 Train OOF) 안에서만 결정됩니다.
2. **결측 처리**: 센서별 중앙값 + 결측 지시자 + 웨이퍼(행) 단위 결측 통계(`row_na_count`, `row_na_ratio`).
   결측 자체가 공정 이상 신호일 수 있어서 "지우기"보다 "특징으로 남기기"를 기본으로 했습니다.
3. **후보 축소**: 단변량 순위 신호 `|AUC − 0.5|`(결측 제외 계산)로 트리용 250개, 선형용 80개, 이탈도용 40개로 나눠 사용.
4. **FDC 파생 변수**: 정상 웨이퍼(y=0)만으로 PCA 정상 매니폴드를 적합해
   `fdc_hotelling_t2`(T², 정상영역 이탈거리), `fdc_spe_q`(SPE/Q, PCA 복원오차), Robust Z 기반 `oos_2/3/5_ratio`,
   `mean/top10/max_abs_z`, `fdc_iso_anom`(IsolationForest)을 생성. **불량 데이터를 보지 않고** 정상 기준선만 학습합니다.
5. **불균형 처리**: SMOTE 대신 `class_weight` + balanced bagging(정상:불량 = 3:1). SMOTE를 쓴 초기 버전은 소수 클래스 과적합으로 Recall이 4.8%까지 떨어졌습니다(아래 3.4).
6. **앙상블**: Bal_LGBM / Bal_XGB / Bal_ET / Quant_LogReg / Quant_SVC 5개 모델의 RepeatedStratifiedKFold OOF 확률을 probit 공간으로 매핑하고, `0.7×ROC-AUC + 0.3×PR-AUC` 기준으로 가중치 격자를 탐색한 뒤 로지스틱 회귀로 캘리브레이션.
7. **임계값**: Train OOF에서 FPR 예산별 threshold를 산출해 Test에 그대로 적용. Test 성능을 보고 임계값을 고르지 않았습니다.

### 3.3 결과 (Test 314건, 불량 21건)

| 지표 | 값 |
|---|---|
| ROC-AUC | **0.8123** (95% Bootstrap CI 0.7170 ~ 0.8927) |
| PR-AUC | **0.2739** (95% Bootstrap CI 0.1666 ~ 0.4703) |

**오경보 예산별 운영점** (threshold는 OOF, 성능은 Test):

| OOF FPR 예산 | TH | Recall | Precision | F1 | Test 오경보 |
|---|---|---|---|---|---|
| ≤ 5% | 0.1885 | 23.8% (5/21) | 38.5% | 0.294 | 8건 (FPR 2.7%) |
| ≤ 8% | 0.1502 | 33.3% (7/21) | 29.2% | 0.311 | 17건 (FPR 5.8%) |
| ≤ 10% | 0.1440 | 38.1% (8/21) | 29.6% | 0.333 | 19건 (FPR 6.5%) |
| ≤ 12% | 0.1307 | 38.1% (8/21) | 21.1% | 0.271 | 30건 (FPR 10.2%) |
| ≤ 14% | 0.1138 | 47.6% (10/21) | 19.6% | 0.278 | 41건 (FPR 14.0%) |
| ≤ 16% | 0.1067 | 47.6% (10/21) | 17.9% | 0.260 | 46건 (FPR 15.7%) |
| ≤ 20% | 0.0931 | 61.9% (13/21) | 18.8% | 0.289 | 56건 (FPR 19.1%) |

단일 "최적 임계값"을 주장하지 않고 **트레이드오프 범위**로 제시합니다. 현장에서는 라인 정지 비용과 놓친 불량 비용의 비율로 이 표에서 한 줄을 고르는 문제이기 때문입니다.

**Global SHAP — 불량 기여도 상위 (앙상블 평균 |SHAP|)**

| 순위 | Feature | 기여도 | 해석 |
|---|---|---|---|
| 1 | `fdc_spe_q` | 0.2774 | 정상 매니폴드 복원오차 — 다변량 이탈이 가장 큰 신호 |
| 2 | `Sensor_103` | 0.1838 | 개별 센서 중 최대 |
| 3 | `fdc_hotelling_t2` | 0.1260 | 정상영역 거리 |
| 4 | `Sensor_59` | 0.1002 | |
| 5 | `Sensor_21` | 0.0472 | |
| 6~9 | `Sensor_33` / `Sensor_205` / `Sensor_81` / `Sensor_102` | 0.0402 / 0.0392 / 0.0392 / 0.0339 | |

→ 익명 센서 하나가 아니라 **"정상 영역에서 얼마나 벗어났는가"라는 다변량 지표**가 가장 강한 신호였습니다. Stage 3 프롬프트가 이 해석을 그대로 이어받습니다.

### 3.4 실험 이력 (같은 Test split 기준)

| 버전 | 구성 | ROC-AUC | 비고 |
|---|---|---|---|
| V1 | SMOTE + LightGBM, TH 0.3 | 0.7481 | Recall 4.8%(1/21) — 소수 클래스 붕괴 |
| V2 | RobustScaler + class_weight, F1 최대 임계값 | 0.7196 | Recall 38.1%로 회복, 순위 성능은 하락 |
| V3 | 상위 50센서 + LGBM/RF soft voting | 0.7010 | 센서 축소가 오히려 손실 |
| **V5** | 정상 기준 FDC 변수 + 5모델 OOF 앙상블 + 캘리브레이션 | **0.8123** | 최종 |

### 3.5 시간순 검증 — Drift를 숨기지 않기

| 검증 | 기간 | 표본 | 불량률 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Random split | 전체 기간 무작위 | 314 | 6.69% (21/314) | 0.8123 | 0.2739 |
| **시간순 (과거→미래)** | Train 2008-07-19 ~ 10-02 / Test 10-02 ~ 10-17 | 1,253 / 314 | 6.94% / 5.41% (17/314) | **0.5476** | **0.0645** |

\* Random split은 stratify로 전체 불량률(6.64%)과 거의 같은 비율이 유지됩니다. 시간순 split은 미래 구간 불량이 17건(5.41%)뿐이라 지표 분산이 더 큽니다.

시간순으로 나누면 ROC-AUC가 0.55까지 떨어지고, OOF에서 정한 FPR≤10%와 14% 임계값으로는 미래 구간 불량 17건을 **한 건도 잡지 못했습니다(Recall 0/17)**.
결론: **이 모델의 0.81은 "같은 기간 안에서의 순위 판별력"이고, 시간이 지나면 확률 분포 자체가 이동해 고정 임계값이 무력해집니다.** 실제 운용에는 rolling baseline / 주기적 재적합이 전제되어야 한다는 것을 지표로 남겼습니다.

### 3.6 산출물 — `stage1_secom/stage1_secom_alarms.json`

| 키 | 내용 |
|---|---|
| `stage` | `stage1_secom_v5` |
| `test_roc_auc` / `test_pr_auc` | 0.8123 / 0.2739 |
| `thresholds` | `medium_fpr14` 0.1138, `high_fpr8` 0.1502 |
| `alarms` | **51건** = 확률 상위 10건 + 임계값(0.1138) 초과분 전체 |
| 알람 1건 | `wafer_id`, `predicted_defect_prob_pct`, `risk_level`(HIGH/MEDIUM), `alarm_triggered`, `actual_label`, `top_anomalous_sensors`(Top-5: `feature`, `shap_impact`, `direction`, `measured_value`, `normal_median`) |

* 51건 구성: HIGH 24건 / MEDIUM 27건, 실제 불량 라벨 10건 포함, 확률 범위 30.47% ~ 11.57%.
* FDC 파생 변수는 원본 센서가 아니므로 `measured_value`가 `"engineered_feature"`, `normal_median`이 `null`로 표기됩니다(Stage 3이 "측정값"과 "파생 지표"를 혼동하지 않게 하기 위한 장치).

### 3.7 시각화

**그림 1. ROC, PR, 오경보 예산별 운영점**

![Stage 1 ROC, PR, operating frontier](assets/fig1_stage1_roc_pr_tradeoff.png)

* (A) Test 314건의 ROC 곡선. V5 앙상블 0.8123이고, 비교 모델은 Bal_ET 0.806, Quant_SVC 0.784, Bal_LGBM 0.777, Bal_XGB 0.776, Quant_LogReg 0.721입니다.
* (B) Precision-Recall 곡선. PR-AUC 0.2739이고, 랜덤 기준선은 6.69%입니다.
* (C) OOF FPR 예산 5~20%별 Test 오경보 건수(막대)와 Recall(선). 3.3의 운영점 표를 그대로 그린 것으로, 예산을 늘리면 Recall이 23.8%에서 61.9%까지 오르는 대신 오경보가 8건에서 56건으로 늘어납니다.

**그림 2. SHAP 상위 신호와 시간순 Drift**

![Stage 1 SHAP top 12 and drift comparison](assets/fig2_stage1_shap_drift.png)

* (A) Bal_XGB 단일 모델의 Global SHAP 상위 12개. `fdc_spe_q` 0.2642, `Sensor_103` 0.1962, `fdc_hotelling_t2` 0.1211, `Sensor_59` 0.1174 순입니다. 3.3의 표는 5개 모델 앙상블 평균이라 값이 조금 다릅니다.
* (B) 랜덤 8:2 split과 시간순 8:2 split 비교. Test ROC-AUC가 0.812에서 0.548로, PR-AUC가 0.274에서 0.065로 떨어집니다. 3.5의 Drift 경고를 그림으로 확인할 수 있습니다.

---

## 4. Stage 2 — Kaggle WM-811K 웨이퍼 맵 결함 패턴 분류

### 4.1 데이터 / Split

| 항목 | 값 |
|---|---|
| 원본 | LSWMD 811,457장 |
| 라벨 보유 | 172,950장 (9클래스, `none` 147,431장 = 85.2%) |
| 입력 | 64×64 uint8 리사이즈 (NEAREST — 0/1/2 다이 상태 보존) |
| Split | 공식 Train 54,355 / Official Test 118,595 |
| 검증 | Train 내부 **Lot 기준 StratifiedGroupKFold** (겹치는 lot 0개) |

랜덤 split 대신 **lot 단위 그룹 분할**을 쓴 이유: 같은 lot의 웨이퍼가 Train/Val에 함께 들어가면 동일 설비, 동일 시점의 이상을 양쪽에서 보게 되어 검증 점수가 낙관적으로 부풀기 때문입니다.
클래스 가중치는 `(1/count)^0.20`으로 완화하고 label smoothing 0.05를 함께 적용해, 강한 가중치가 Precision을 붕괴시키는 것을 막았습니다.

### 4.2 모델

* `WaferResNet` (PyTorch, Colab T4), 회전 및 뒤집기 기하 증강
* AdamW(lr 1.5e-3, wd 1e-4) + CosineAnnealing, 20 epoch, Lot-Val Macro-F1 최고 체크포인트 저장
* 추론 시 **4-way TTA**(0°/90°/180°/270° 확률 평균)

### 4.3 결과 — Official Test 118,595장

| 지표 | 값 |
|---|---|
| **Macro-F1** | **0.7125** |
| Macro Precision | 0.7331 |
| Macro Recall | 0.7040 |
| Accuracy | 95.88% |
| Lot-grouped Val Macro-F1 | 0.9417 |

| 클래스 | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Center | 0.4807 | 0.6599 | 0.5562 | 832 |
| Donut | 0.6818 | 0.6164 | 0.6475 | 146 |
| Edge-Loc | 0.5923 | 0.7359 | 0.6564 | 2,772 |
| Edge-Ring | 0.8917 | 0.6581 | 0.7573 | 1,126 |
| Loc | 0.6324 | 0.5606 | 0.5943 | 1,973 |
| Near-full | 0.9111 | 0.8632 | 0.8865 | 95 |
| Random | 0.7578 | 0.7549 | 0.7563 | 257 |
| Scratch | 0.6673 | 0.5065 | 0.5759 | 693 |
| none | 0.9831 | 0.9807 | 0.9819 | 110,701 |

* **Accuracy 95.88%는 `none`이 93.3%인 구성 때문**입니다. 실제 판별력은 Macro-F1(0.7125)로 읽어야 합니다.
* 랜덤 split만 쓴 v1은 Macro-F1 0.6478 / Accuracy 94.01%였고, lot 그룹 분할 + 완화된 클래스 가중치 + TTA를 적용한 v2에서 0.7125로 올렸습니다.
* 약한 클래스는 **Scratch(F1 0.5759, Recall 0.5065)** 와 **Center(0.5562)**. Scratch는 방향성 있는 가는 선이라 64×64 다운샘플에서 형태가 뭉개지고, Center는 Edge-Loc/Donut과 경계가 모호합니다. 개선 우선순위: 해상도 96~128 상향, 스크래치를 지우는 증강 회피, 혼동 쌍(Center↔Edge-Loc/Donut) 전용 손실 가중.

### 4.4 산출물 — `stage2_wm811k/stage2_wm811k_samples.json`

* `test_macro_f1`: 0.7125
* `samples`: 결함 클래스 8종(=`none` 제외)별 **정답을 맞힌 표본 중 예측 신뢰도 최고** 1장씩.
* 각 샘플: `wafer_map_id`, `lot_name`, `predicted_pattern`, `confidence_pct`, `fail_die_ratio_pct`, `actual_pattern` — 8건 모두 `predicted == actual`. Stage 3의 EDS 입력으로 사용됩니다.

### 4.5 시각화

**그림 3. Official Test 혼동행렬과 클래스별 F1**

![Stage 2 confusion matrix and per-class F1](assets/fig3_stage2_cm_f1.png)

* (A) Official Test 118,595장의 행 기준 정규화 혼동행렬. `none`과 Near-full은 대각에 집중되지만, Center는 `none` 26.3%와 Edge-Loc 7.6%로, Loc은 Edge-Loc 9.4%, Donut 2.1%, `none` 20.6%로 흩어집니다. 4.3의 클래스별 표에서 Center와 Loc이 약하게 나오는 것과 같은 방향입니다.
* (B) v1(회색)과 v2(파랑)의 클래스별 F1 비교. 범례에 v1 Macro-F1 0.6478, v2 Macro-F1 0.7125가 표기되어 있습니다.

**그림 4. 결함 패턴 8종 대표 웨이퍼 맵**

![Stage 2 representative wafer maps](assets/fig4_stage2_wafer_gallery.png)

* 클래스별 대표 웨이퍼 맵 8장으로, 각 패널에 예측 신뢰도, 정답 패턴, 불량 다이 비율이 함께 표기됩니다. 범례는 0이 웨이퍼 밖, 1이 정상 다이, 2가 불량 다이입니다.
* Center는 중심부 군집, Donut은 고리형, Edge-Ring은 테두리 전체, Scratch는 방향성 있는 가는 선, Near-full은 전면 불량으로, 클래스마다 공간 패턴이 뚜렷하게 다릅니다.

---

## 5. Stage 3 — LLM 통합 알람 리포트

### 5.1 구조

* `google-genai` + **`gemini-3.5-flash-lite`**, `temperature=0.2`
* `response_mime_type="application/json"` + **`response_schema=FabAlarmReport`(Pydantic)** 로 스키마 강제, 응답은 `FabAlarmReport.model_validate_json()`으로 검증 후 사용
* 입력: Stage 1 알람 1건 + Stage 2 웨이퍼 샘플 1건 + `scenario_id` / `integration_note`를 JSON 한 덩어리로 전달

```python
class FabAlarmReport(BaseModel):
    severity: Literal["CRITICAL", "HIGH", "MEDIUM"]
    headline: str
    sensor_anomaly_analysis: str
    wafer_pattern_diagnosis: str
    recommended_actions: list[str]
    confidence_and_caveats: str
```

### 5.2 프롬프트 설계 — "모르는 것을 지어내지 않게"

1. **익명 센서 환각 차단**: SECOM의 `Sensor_103` 같은 이름에 온도, 압력, RF Power 같은 물리량을 **추측하거나 만들어내지 말 것**. SHAP 기여도와 방향, 정상 중앙값 대비 이탈, FDC 지표(`fdc_spe_q`=PCA 복원오차, `fdc_hotelling_t2`=정상영역 이탈거리)에 근거해서만 서술.
2. **도메인 연결**: 웨이퍼 패턴(Edge-Ring, Edge-Loc, Center, Donut, Scratch, Loc, Random, Near-full)은 식각/증착 균일도, 포커스 링 마모, CMP 스크래치, 로봇암 핸들링 같은 일반 공정 지식으로 점검 포인트를 연결.
3. **톤**: 한국어, 실무 보고서체, 간결하게.
4. 구조화 출력으로 `severity`는 enum 밖 값이 나올 수 없고, `recommended_actions`는 문자열 리스트로 고정됩니다.

### 5.3 실제 생성된 리포트 3건

| 케이스 | Stage 1 입력 | Stage 2 입력 | severity |
|---|---|---|---|
| `CASE_01_EDGE_LOC` | wafer 228, 30.47% (HIGH, 실제 라벨 정상) | wafer_map 83707, **Edge-Loc** 100.00%, 불량 다이 22.03% | **HIGH** |
| `CASE_02_EDGE_RING` | wafer 11, 28.58% (HIGH, 실제 불량) | wafer_map 61391, **Edge-Ring** 99.79%, 30.65% | **CRITICAL** |
| `CASE_03_SCRATCH` | wafer 238, 27.50% (HIGH, 실제 불량) | wafer_map 31159, **Random** 99.84%, 50.85% | **HIGH** |

**CASE_01 — HIGH**
> [통합 관제 알람] 센서 이상 징후 감지 및 EDS 웨이퍼 빈맵 Edge-Loc 패턴 발생

* 센서: 예측 확률 30.47%, `Sensor_103`과 `Sensor_205`가 불량 위험 증가 방향으로 기여. `Sensor_205`는 정상 중앙값 7.66 대비 13.31로 크게 이탈, FDC 다변량 지표와 연계해 챔버 내 국소 불안정성으로 해석.
* 패턴: 100% 신뢰도 Edge-Loc → 특정 방위각 방향의 식각/증착 비대칭, 포커스 링 마모, 가스 분산 불균일 가능성.
* 조치: 에지 영역 포커스 링 및 베벨 점검 / 로봇암 얼라인먼트와 안착 상태 검사 / `Sensor_103`과 `Sensor_205` 관련 변수 Drift 추세 분석.
* 주의: 익명 센서이므로 물리량으로 단정하지 말고 통계적 이상으로 해석.

**CASE_02 — CRITICAL**
> [FDC/EDS 통합경보] 인라인 센서(Sensor_59 등) 다변량 이탈 및 EDS 웨이퍼 맵 Edge-Ring 패턴 검출

* 센서: 28.58% (HIGH), `fdc_spe_q`와 `fdc_hotelling_t2` 상승. `Sensor_59` 측정값 25.0836 vs 정상 중앙값 0.8018로 급격한 편차.
* 패턴: 99.79% 신뢰도 Edge-Ring, 불량 다이 30.65% → 에지 식각/증착 균일도 저하, 에지 플라즈마 불균일.
* 조치: 에지 링 마모 및 교체 주기 확인 / 상위 이탈 센서 연동 설비 파라미터 로깅 분석 / 동일 lot 및 전후 lot 에지 수율 모니터링 강화.
* severity가 HIGH가 아닌 CRITICAL로 올라간 이유: 센서 등급(HIGH) + 패턴 심각도(불량 다이 30.65%)를 종합 판단한 결과.

**CASE_03 — HIGH**
> [FDC/EDS 통합알람] Wafer #238 인라인 센서(Sensor_59, Sensor_205) 이상 이탈 및 EDS Random 결함 패턴 감지

* 센서: 27.5%, `Sensor_59` 8.9764(정상 0.8018), `Sensor_205` 15.27(정상 7.66)로 이탈, 다만 `fdc_spe_q`는 정상 방향 기여 → 개별 센서 국소 변동이 두드러짐.
* 패턴: 99.84% 신뢰도 Random, 불량 다이 50.85% → 파티클 오염, 챔버 이물, 핸들링 마찰.
* 조치: 해당 챔버 하드웨어 및 파티클 모니터링 로그 점검 / lot40466 전단 챔버 청정도 확인 / 로봇암 및 이송 경로 마모 긴급 점검.

> ※ `CASE_03_SCRATCH`는 시나리오 ID이며, 실제 매핑된 표본(`samples[6]`)은 **Random** 패턴입니다. 리포트 본문도 Random 기준으로 생성되었습니다(시나리오 ID와 표본 패턴의 불일치를 그대로 기록).

---

## 6. 한계와 개선 방향 (면접 대비 정리)

1. **시간 Drift — 가장 큰 리스크.**
   Random split 0.8123 → 시간순 split 0.5476, 미래 구간 Recall 0/17. 확률 분포가 이동하면 고정 임계값 운영이 무너집니다.
   → *개선*: 정상 데이터 rolling baseline(최근 N lot 단위 재적합), PSI/KS 기반 분포 감시, 시간 가중 학습과 검증, 임계값 자동 재산정, 캘리브레이터 주기 재적합.

2. **극단 불균형에서의 지표 선택.**
   PR-AUC 0.2739는 base rate(6.64%)의 약 4배로, "쓸 만한 신호는 있지만 정밀도는 낮다"는 뜻입니다.
   → *개선*: FPR 예산 기반 운영 정책 + 비용 행렬(놓친 불량 vs 오경보), 정상만 학습하는 이상탐지(SPE/T², AutoEncoder)와 지도 모델의 2단 구성.

3. **익명 센서의 해석 한계.**
   SHAP은 "어느 신호가 움직였는가"까지만 말합니다. 물리 원인은 단정 불가 — 그래서 Stage 3 프롬프트가 물리량 추측을 금지하고, `confidence_and_caveats`에 한계를 명시적으로 남기게 했습니다.
   → *개선*: 실제 Fab이라면 센서 메타데이터 매핑표(설비, 챔버, 파라미터)를 붙여 원인 후보를 좁히는 계층 추가.

4. **검증 설계.**
   Stage 2는 lot 그룹 분할을 적용했지만 Stage 1은 아직 웨이퍼/로트 그룹 분할이 아닙니다. 같은 기간 내 랜덤 split과 시간 split 결과를 **분리해서 보고**하는 것을 원칙으로 삼았습니다.
   → *개선*: Stage 1도 lot 및 시간 그룹 분할을 기본 검증으로 승격, 두 지표를 항상 함께 보고.

5. **WM-811K Train/Test Prior Shift.**
   공식 Test는 `none`이 93.3%(110,701/118,595)로 학습 분포(라벨 보유 전체 기준 85.2%)와 다릅니다. 게다가 lot 누수를 제거한 뒤에도 Lot-Val 0.9417 → Official Test 0.7125로 격차가 큽니다. 이는 (a) prior 차이 (b) 공식 Test가 다른 시기, 다른 제품 구성일 가능성 (c) `none` 다수 클래스의 손실 지배를 함께 의심하게 합니다.
   → *개선*: 클래스 prior 보정 후 재평가, `none` 제외 Macro-F1 병기, lot 단위 재구성 검증, 혼동행렬 비용 분석.

6. **LLM 계층 평가가 아직 정성 3건.**
   → *개선*: 골든셋(30 시나리오 내외)으로 ① 스키마 준수율 ② 리포트에 인용된 수치가 입력 JSON과 일치하는지 **자동 수치 검증**(수치 hallucination 탐지) ③ 권고 조치의 도메인 적합성 rubric 평가. `temperature=0.2` 고정 + 입력/출력 로그로 재현성 확보.

7. **Stage 1 ↔ Stage 2 결합의 임의성.**
   SECOM `wafer_id`와 WM-811K `wafer_map_id`는 실제로 같은 웨이퍼가 아닙니다. 통합 시나리오는 **관제 구조를 시연하기 위한 매핑**이며, `integration_note`에도 "가상 스마트 팹 통합 관제 시나리오"로 표기했습니다. 실데이터에서는 MES의 lot/wafer ID로 조인해야 합니다.

---

## 7. 재현 방법

1. 위 Colab 배지를 눌러 노트북을 엽니다.
2. (Stage 3만 필요) Colab 좌측 🔑 **Secrets**에 `GEMINI_API_KEY`를 등록합니다. **코드에 키를 하드코딩하지 않았습니다** — `userdata.get()` → 환경변수 → `getpass()` 순서로만 읽습니다.
3. 셀을 위에서부터 실행합니다.
   * Stage 1 → `stage1_secom_alarms.json`
   * Stage 2 → kagglehub로 WM-811K 다운로드 → `stage2_wm811k_samples.json`
   * Stage 3 → `stage3_alarm_reports.json`
4. 산출 파일명은 이 레포의 각 폴더 파일명과 동일합니다.

---

## 8. 데이터 출처

* **UCI Machine Learning Repository** — SECOM (Semiconductor Manufacturing Process)
  https://archive.ics.uci.edu/dataset/179/secom
* **Kaggle** — WM-811K Wafer Map (`qingyi/wm811k-wafer-map`, 원본 MIR Lab, KAIST)
  https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map

## 9. 참고

* 모든 수치는 이 레포의 노트북 실행 출력과 JSON 산출물에서 그대로 인용했습니다.
* 시각화 이미지 4종은 `assets/`에 포함했고, 모델 가중치(`.pt`)와 원본 데이터는 포함하지 않았습니다.
