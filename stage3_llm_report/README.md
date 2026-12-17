# Stage 3 — LLM 기반 통합 공정 알람 리포트

Stage 1(인라인 센서 이상 + SHAP 근거)과 Stage 2(EDS 웨이퍼 결함 패턴)를 한 입력으로 묶어, 공정 엔지니어가 바로 읽고 움직일 수 있는 알람 리포트를 생성합니다.

| 파일 | 내용 |
|---|---|
| `stage3_alarm_reports.json` | 실제 실행 산출물 — 통합 시나리오 3건(입력 페이로드 + 생성 리포트) |
| `../notebooks/semiconductor_defect_pipeline.ipynb` | 프롬프트·스키마·호출 코드 |

## 구성

* **모델**: `google-genai` + `gemini-3.5-flash-lite`, `temperature=0.2`
* **구조화 출력**: `response_mime_type="application/json"` + `response_schema=FabAlarmReport`(Pydantic) → 응답을 `model_validate_json()`으로 검증
* **입력**: `scenario_id`, `integration_note`, `stage1_inline_sensor`, `stage2_eds_wafer_map`을 담은 JSON
* **API 키**: 코드에 하드코딩하지 않음 — Colab Secrets(`GEMINI_API_KEY`) → 환경변수 → `getpass()` 순

```python
class FabAlarmReport(BaseModel):
    severity: Literal["CRITICAL", "HIGH", "MEDIUM"]
    headline: str
    sensor_anomaly_analysis: str        # SHAP 상위 센서·FDC 지표의 정상 중앙값 대비 이탈
    wafer_pattern_diagnosis: str        # WM-811K 패턴이 시사하는 공정 메커니즘
    recommended_actions: list[str]      # 1차 점검 액션 3건
    confidence_and_caveats: str         # 익명 센서 한계, 시간 Drift 주의
```

## 프롬프트 설계 — 환각 차단

1. SECOM 센서명(`Sensor_103` 등)은 익명화되어 있으므로 **온도·압력·RF Power 같은 물리량을 추측하거나 지어내지 말 것.** SHAP 기여도·방향, 정상 중앙값 대비 이탈, FDC 지표(`fdc_spe_q`=PCA 복원오차, `fdc_hotelling_t2`=정상영역 이탈거리)에 근거해서만 서술.
2. 웨이퍼 패턴은 식각/증착 균일도, 포커스 링 마모, CMP 스크래치, 로봇암 핸들링 같은 일반 공정 지식으로 점검 포인트를 연결.
3. 한국어, 실무 보고서 톤, 간결하게.
4. JSON 스키마 강제로 `severity`는 enum 밖 값이 불가능하고, 조치 항목은 문자열 리스트로 고정.

## 실제 생성된 3건

| 케이스 | Stage 1 입력 | Stage 2 입력 | severity | headline |
|---|---|---|---|---|
| `CASE_01_EDGE_LOC` | wafer 228 · 30.47% · HIGH · 실제 정상 | 83707 · Edge-Loc · 100.00% · 22.03% | HIGH | [통합 관제 알람] 센서 이상 징후 감지 및 EDS 웨이퍼 빈맵 Edge-Loc 패턴 발생 |
| `CASE_02_EDGE_RING` | wafer 11 · 28.58% · HIGH · 실제 불량 | 61391 · Edge-Ring · 99.79% · 30.65% | CRITICAL | [FDC/EDS 통합경보] 인라인 센서(Sensor_59 등) 다변량 이탈 및 EDS 웨이퍼 맵 Edge-Ring 패턴 검출 |
| `CASE_03_SCRATCH` | wafer 238 · 27.50% · HIGH · 실제 불량 | 31159 · **Random** · 99.84% · 50.85% | HIGH | [FDC/EDS 통합알람] Wafer #238 인라인 센서(Sensor_59, Sensor_205) 이상 이탈 및 EDS Random 결함 패턴 감지 |

### 리포트 본문 요지

* **CASE_01**: `Sensor_205` 13.31 vs 정상 중앙값 7.66 이탈, `Sensor_103` 위험 방향 기여 → 챔버 국소 불안정성. Edge-Loc은 특정 방위각 식각/증착 비대칭·포커스 링 마모. 조치: 포커스 링/베벨 점검, 로봇암 얼라인먼트, Drift 추세 분석.
* **CASE_02**: `Sensor_59` 25.0836 vs 0.8018 급편차, `fdc_spe_q`·`fdc_hotelling_t2` 상승. Edge-Ring 30.65% → 에지 식각/증착 균일도 저하·에지 플라즈마 불균일. 조치: 에지 링 마모·교체 주기, 센서 연동 파라미터 로깅 분석, 전후 lot 에지 수율 모니터링. **severity CRITICAL**은 센서 등급(HIGH) + 패턴 심각도(불량 다이 30.65%) 종합 판단 결과.
* **CASE_03**: `Sensor_59` 8.9764, `Sensor_205` 15.27 이탈이나 `fdc_spe_q`는 정상 방향 → 개별 센서 국소 변동. Random 50.85% → 파티클 오염·챔버 이물·핸들링 마찰. 조치: 파티클 모니터링 로그, lot40466 청정도, 로봇암 마모 긴급 점검.

> ※ `CASE_03_SCRATCH`는 시나리오 ID이며 실제 매핑 표본은 **Random** 패턴입니다. 리포트도 Random 기준으로 생성되었습니다(입력 페이로드에 그대로 남아 있음).

## `stage3_alarm_reports.json` 스펙

```json
[
  {
    "input": {
      "scenario_id": "CASE_01_EDGE_LOC",
      "integration_note": "가상 스마트 팹 통합 관제 시나리오 (SECOM 인라인 센서 이벤트 + WM-811K EDS 빈맵 이벤트 매핑)",
      "stage1_inline_sensor": { "...": "stage1_secom_alarms.json의 알람 1건" },
      "stage2_eds_wafer_map": { "...": "stage2_wm811k_samples.json의 샘플 1건" }
    },
    "report": {
      "severity": "HIGH",
      "headline": "...",
      "sensor_anomaly_analysis": "...",
      "wafer_pattern_diagnosis": "...",
      "recommended_actions": ["...", "...", "..."],
      "confidence_and_caveats": "..."
    }
  }
]
```

* 3건 모두 Pydantic 스키마 검증을 통과한 실제 모델 출력입니다(수정·보정 없음).
* SECOM `wafer_id`와 WM-811K `wafer_map_id`는 실제로 같은 웨이퍼가 아닙니다. 이 결합은 **관제 구조 시연용 매핑**이며 `integration_note`에 명시되어 있습니다.
