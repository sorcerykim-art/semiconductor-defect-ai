# Stage 1 — UCI SECOM 인라인 공정 센서 불량 예측

SECOM 설비 센서 590개로 "이 웨이퍼가 불량으로 끝날 확률"을 예측하고, 그 판단 근거(SHAP 상위 센서)를 Stage 3에 넘길 형태로 뽑는 단계입니다.

| 파일 | 내용 |
|---|---|
| `stage1_secom_alarms.json` | 실제 실행 산출물 — 알람 페이로드 51건 |
| `../assets/fig1_stage1_roc_pr_tradeoff.png` | ROC, PR, 오경보 예산별 운영점 |
| `../assets/fig2_stage1_shap_drift.png` | SHAP 상위 12개, 시간순 Drift 비교 |
| `../notebooks/semiconductor_defect_pipeline.ipynb` | 전체 코드 (V1~V5 실험 포함) |

## 데이터

* 1,567 wafer × 590 sensor, 불량 104건 (**6.64%**)
* 결측 41,951셀, 결측률 50% 이상 센서 28개
* Test 314건(stratified) — 불량 21건

## 방법 요약

1. **누수 차단**: 대치, 센서 선별, 스케일링, 임계값, 앙상블 가중치를 전부 Train(또는 Train OOF)에서만 결정, Test는 마지막 1회 평가.
2. **결측**: 센서별 중앙값 + 결측 지시자 + 웨이퍼 단위 결측 통계(`row_na_count`, `row_na_ratio`).
3. **후보 축소**: 단변량 신호 `|AUC−0.5|` 순위로 트리 250개 / 선형 80개 / 이탈도 40개.
4. **FDC 파생 변수** (정상 웨이퍼만으로 적합):
   `fdc_hotelling_t2`(T²), `fdc_spe_q`(SPE/Q, PCA 복원오차), `oos_2/3/5_ratio`, `mean/top10/max_abs_z`, `fdc_iso_anom`.
5. **불균형**: SMOTE 대신 `class_weight` + balanced bagging(3:1). SMOTE 버전은 Recall 4.8%로 붕괴.
6. **앙상블**: Bal_LGBM / Bal_XGB / Bal_ET / Quant_LogReg / Quant_SVC → OOF(RepeatedStratifiedKFold) 확률을 probit 매핑 후 `0.7×AUC+0.3×PR-AUC`로 가중치 격자 탐색, 로지스틱 캘리브레이션.
7. **임계값**: OOF FPR 예산으로 결정.

## 성능 (Test 314건)

| 지표 | 값 |
|---|---|
| ROC-AUC | 0.8123 (95% CI 0.7170~0.8927) |
| PR-AUC | 0.2739 (95% CI 0.1666~0.4703) |

| OOF FPR 예산 | TH | Recall | Precision | Test 오경보 |
|---|---|---|---|---|
| ≤ 5% | 0.1885 | 23.8% (5/21) | 38.5% | 8건 |
| ≤ 8% | 0.1502 | 33.3% (7/21) | 29.2% | 17건 |
| ≤ 10% | 0.1440 | 38.1% (8/21) | 29.6% | 19건 |
| ≤ 14% | 0.1138 | 47.6% (10/21) | 19.6% | 41건 |
| ≤ 20% | 0.0931 | 61.9% (13/21) | 18.8% | 56건 |

## Global SHAP 상위

`fdc_spe_q` 0.2774, `Sensor_103` 0.1838, `fdc_hotelling_t2` 0.1260, `Sensor_59` 0.1002, `Sensor_21` 0.0472, `Sensor_33` 0.0402, `Sensor_205` 0.0392

→ 개별 익명 센서보다 **정상 매니폴드 대비 다변량 이탈**이 가장 강한 신호.

## 시간순 검증 (Drift)

| Split | ROC-AUC | PR-AUC | 비고 |
|---|---|---|---|
| Random | 0.8123 | 0.2739 | 같은 기간 내 순위 판별력 |
| 과거→미래 (2008-07-19~10-02 → 10-02~10-17) | **0.5476** | **0.0645** | FPR≤10%와 14%에서 **Recall 0/17** |

고정 임계값 운영은 Drift에 취약합니다. rolling baseline / 주기 재적합이 전제되어야 합니다.

## 시각화

**ROC, PR, 오경보 예산별 운영점**

![Stage 1 ROC, PR, operating frontier](../assets/fig1_stage1_roc_pr_tradeoff.png)

* (A) ROC 곡선. V5 앙상블 0.8123, Bal_ET 0.806, Quant_SVC 0.784, Bal_LGBM 0.777, Bal_XGB 0.776, Quant_LogReg 0.721.
* (B) PR 곡선, PR-AUC 0.2739 (랜덤 기준선 6.69%).
* (C) FPR 예산별 Test 오경보 건수와 Recall. 위 성능 표의 운영점을 그대로 그린 그림입니다.

**SHAP 상위 신호와 시간순 Drift**

![Stage 1 SHAP top 12 and drift comparison](../assets/fig2_stage1_shap_drift.png)

* (A) Bal_XGB 단일 모델 기준 Global SHAP 상위 12개. `fdc_spe_q` 0.2642, `Sensor_103` 0.1962, `fdc_hotelling_t2` 0.1211, `Sensor_59` 0.1174 순입니다. 위 Global SHAP 표는 5개 모델 앙상블 평균이라 값이 다릅니다.
* (B) 랜덤 8:2 split 대비 시간순 8:2 split. Test ROC-AUC 0.812에서 0.548로, Test PR-AUC 0.274에서 0.065로 떨어집니다.

## `stage1_secom_alarms.json` 스펙

```json
{
  "stage": "stage1_secom_v5",
  "test_roc_auc": 0.8123,
  "test_pr_auc": 0.2739,
  "thresholds": { "medium_fpr14": 0.1138, "high_fpr8": 0.1502 },
  "alarms": [
    {
      "wafer_id": 228,
      "predicted_defect_prob_pct": 30.47,
      "risk_level": "HIGH",
      "alarm_triggered": true,
      "actual_label": 0,
      "top_anomalous_sensors": [
        {
          "feature": "Sensor_103",
          "shap_impact": 0.2352,
          "direction": "불량 위험 증가",
          "measured_value": -0.0049,
          "normal_median": -0.0102
        }
      ]
    }
  ]
}
```

* 총 **51건** = 확률 상위 10건 + 임계값(0.1138) 초과분 전체.
* 구성: **HIGH 24 / MEDIUM 27**, 실제 불량 라벨 10건 포함, 확률 30.47% ~ 11.57%.
* `risk_level`: `HIGH`(≥0.1502) / `MEDIUM`(≥0.1138). 모든 항목 `alarm_triggered=true`.
* FDC 파생 변수는 원본 센서가 아니므로 `measured_value="engineered_feature"`, `normal_median=null`.
