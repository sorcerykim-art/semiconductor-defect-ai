# Stage 2 — Kaggle WM-811K 웨이퍼 맵 결함 패턴 분류

EDS 웨이퍼 빈맵 이미지를 9개 패턴(Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, none)으로 분류합니다. Stage 3의 EDS 입력(결함 패턴 + 신뢰도 + 불량 다이 비율)을 만드는 단계입니다.

| 파일 | 내용 |
|---|---|
| `stage2_wm811k_samples.json` | 실제 실행 산출물 — 결함 패턴 8종 대표 샘플 + Official Test Macro-F1 |
| `../notebooks/semiconductor_defect_pipeline.ipynb` | 전체 코드 (v1 → v2 개선 포함) |

## 데이터 / Split

| 항목 | 값 |
|---|---|
| 원본 | LSWMD 811,457장 |
| 라벨 보유 | 172,950장 (`none` 147,431 = 85.2%) |
| 입력 | 64×64 uint8, NEAREST 리사이즈 (0/1/2 다이 상태 보존) |
| Train | 54,355 (공식 Training split) |
| Official Test | 118,595 (`none` 110,701 = 93.3%) |
| 내부 검증 | Train 내 Lot 기준 StratifiedGroupKFold (겹치는 lot **0개**) |

랜덤 split을 쓰지 않은 이유: 같은 lot이 Train/Val에 걸치면 동일 설비와 시점의 이상을 양쪽에서 보게 되어 검증이 낙관적으로 부풀기 때문입니다.

## 모델

* `WaferResNet` (PyTorch, Colab T4), 회전 및 뒤집기 기하 증강
* 클래스 가중치 `(1/count)^0.20`(완화) + label smoothing 0.05 — 강한 가중치가 Precision을 무너뜨리는 것을 방지
* AdamW(lr 1.5e-3, wd 1e-4) + CosineAnnealing, 20 epoch, Lot-Val Macro-F1 최고 체크포인트
* 추론: **4-way TTA**(0°/90°/180°/270° 확률 평균)

## 성능 (Official Test 118,595장)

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

### 읽는 법

* Accuracy 95.88%는 `none`이 93.3%인 구성 때문입니다. **실제 판별력은 Macro-F1 0.7125**로 봐야 합니다.
* v1(랜덤 split, 증강만): Macro-F1 0.6478 / Accuracy 94.01% → v2(lot 그룹 분할 + 완화 가중치 + TTA): **0.7125**.
* 약한 클래스: **Scratch**(F1 0.5759, Recall 0.5065), **Center**(0.5562). 가는 방향성 결함이 64×64에서 뭉개지고, Center는 Edge-Loc/Donut과 경계가 모호합니다.
* 개선: 해상도 96~128 상향, 스크래치를 지우는 증강 회피, 혼동 쌍 전용 손실 가중, prior 보정 후 재평가.

## `stage2_wm811k_samples.json` 스펙

```json
{
  "test_macro_f1": 0.7125,
  "samples": [
    {
      "wafer_map_id": 124557,
      "lot_name": "lot45501",
      "predicted_pattern": "Center",
      "confidence_pct": 96.88,
      "fail_die_ratio_pct": 15.3,
      "actual_pattern": "Center"
    }
  ]
}
```

* `samples`는 **결함 8종(=`none` 제외)별 1장**, 정답을 맞힌 표본 중 예측 신뢰도가 가장 높은 웨이퍼입니다.

| # | wafer_map_id | lot | 패턴 | 신뢰도 | 불량 다이 비율 |
|---|---|---|---|---|---|
| 1 | 124557 | lot45501 | Center | 96.88% | 15.30% |
| 2 | 45427 | lot41961 | Donut | 99.94% | 21.02% |
| 3 | 83707 | lot43672 | Edge-Loc | 100.00% | 22.03% |
| 4 | 61391 | lot42696 | Edge-Ring | 99.79% | 30.65% |
| 5 | 144783 | lot46359 | Loc | 99.26% | 5.27% |
| 6 | 31980 | lot40499 | Near-full | 99.89% | 100.00% |
| 7 | 31159 | lot40466 | Random | 99.84% | 50.85% |
| 8 | 96819 | lot44216 | Scratch | 99.88% | 27.19% |

* 8건 전부 `predicted_pattern == actual_pattern`.
* `fail_die_ratio_pct` = 불량 다이 수 / (정상+불량 다이 수) × 100.
