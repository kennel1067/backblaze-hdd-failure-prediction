# Backblaze HDD 고장 예측: 현장 규칙 vs 머신러닝

데이터센터 하드디스크(HDD)의 SMART 기록으로 **"이 디스크가 앞으로 7일 안에 고장 날까?"**를 예측하고,
Backblaze가 현장에서 쓰는 단순 규칙(SMART 5지표 중 하나라도 0보다 크면 위험)과 비교합니다.

> 데이터분석 과목 기말 프로젝트 (개인)

## 연구 질문

1. 같은 점검 인력(같은 경보 수)으로 ML이 규칙보다 고장 디스크를 **더 많이, 더 일찍** 잡는가?
2. 하루 점검 예산이 N대일 때 고장을 몇 %나 미리 잡을 수 있는가?
3. 최근 변화(7일 변화량)를 보는 것이 현재값만 보는 것보다 얼마나 도움이 되는가?
4. 그 결과가 분기마다 꾸준한가, 학습 기간을 늘리면 좋아지는가?

## 데이터

| 항목 | 내용 |
|---|---|
| 출처 | [Backblaze Drive Stats (Hard Drive Data and Stats)](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) |
| 기간 | 2023 Q1 ~ 2026 Q2 (1,277일, 분기별 zip 14개, 압축 약 16GB) |
| 단위 | 1행 = 디스크 1대의 하루 (하루 24만~35만 대) |
| 고장 | 15,900건 (`failure`=1은 고장 전 마지막 가동일) |
| 열 | 메타 11개(date, serial_number, model, capacity_bytes, failure, datacenter 등) + SMART 93종 × raw/normalized |

데이터는 Backblaze가 공개한 것이며, 사용 시 출처(Backblaze)를 밝혀야 하고 데이터 자체를 판매할 수 없습니다.
용량 문제로 **데이터는 저장소에 포함하지 않습니다.** 아래 방법으로 직접 받아야 합니다.

## 실행 방법

### 1. 환경 준비 (Python 3.10 이상)

```bash
git clone <this-repo-url>
cd <repo>
python -m venv .venv
# Windows: .venv\Scripts\activate   /   macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # src/hddfail 패키지를 노트북에서 import 할 수 있게 설치
```

### 2. 데이터 받기

```bash
python scripts/download_data.py              # 2023Q1 ~ 2026Q2 → data/raw/
python scripts/download_data.py 2025Q1 2025Q4  # 일부 구간만
```

직접 받으려면 위 출처 페이지에서 `data_Q{분기}_{연도}.zip`을 받아 `data/raw/`에 넣으면 됩니다. 압축은 풀지 않습니다.

### 3. 전처리 (zip → 하루 단위 parquet)

```bash
python -m hddfail.extract --workers 12   # 1,277일 → data/daily/YYYY-MM-DD.parquet (약 15GB, 수 분)
```

- 3.5인치 HDD 데이터 디스크만 남깁니다(SSD·2.5인치 부팅용 제외, 모델명 표기 통일: `src/hddfail/drives.py`).
- 메타 10개 + SMART raw 34개 열만 저장하고, 열이 없던 시기(2023 상반기 위치 정보 등)는 NaN으로 채워 모든 날의 스키마를 맞춥니다.
- 중간에 멈춰도 다시 실행하면 남은 날짜만 처리합니다. `data/manifest.csv`(날짜별 행·고장 수)와 `data/failures.parquet`(전체 고장 목록)도 함께 만듭니다.

### 4. 노트북 실행 (순서대로)

| 노트북 | 내용 |
|---|---|
| `01_data_overview` | 데이터 규모, 제조사·모델 목록 |
| `02_eda` | 기술통계, 상관계수, 고장 전 SMART 변화 |
| `03_main_experiment_N7` | 샘플링 × 변수 구성 × 이동 통계 × 알고리즘 비교 (PR-AUC) |
| `04_final_evaluation` | 규칙 vs ML, 상위 N대 포착률, 혼동행렬, 리드타임, 변수 중요도, N=1/30 |
| `05_walkforward_A` | 분기별 규칙 vs ML (워크포워드) |
| `06_train_window_B` | 학습 기간 길이 비교 |
| `07_kmeans_undersampling` | 군집 기반 언더샘플링 추가 실험 |
| `08_real_test_2026Q2` | 최종 모델 실전 검증 (한 번만 실행) |

## 분석 설계 요약

- **라벨**: 기준일 t의 행은 그 디스크의 고장일 d가 `t ≤ d < t+N`이면 1. 메인 N=7, 비교 N=1·30. 데이터 끝 N일은 라벨을 알 수 없어 제외.
- **분할(시간순)**: 학습 2023-01~2025-06 / 검증 2025 Q3 / 테스트 2025 Q4~2026 Q1 / 실전 2026 Q2. 경계마다 N일을 비워 미래 정보 누수를 막음.
- **대상**: Seagate·Toshiba·WDC·HGST의 3.5인치 데이터 디스크. SSD와 2.5인치 부팅용 디스크는 제외.
- **정제** (`src/hddfail/data.py`): SMART가 전부 비어 있는 행(신규 설치 첫날·수집 실패, 용량 −1로 기록, 2023~2024에만 존재) 제외. 고장 후 다시 나타나는 디스크(386대)는 첫 고장만 인정하고 그 이후 행 제외.
- **변수**: SMART raw(공통 / 공통+제조사별 / 제조사별 모델), 오류 카운터 7일 변화량, 제조사·용량. 시리얼 번호, 날짜, 서버 위치 ID는 변수로 쓰지 않음.
- **샘플링**: 실제 비율(주 1회 전체 스냅샷) / 정상 디스크 다운샘플링 / 1:1 / K-means 군집 기반. 테스트는 항상 실제 비율 전체.
- **모델**: Backblaze 규칙(기준선), K-means 이상 점수(비지도), 로지스틱 회귀, 랜덤 포레스트, LightGBM.
- **평가**: PR-AUC(전체 비교), 같은 경보 수에서 규칙 vs ML, 하루 상위 N대 포착률, 디스크 단위 재현율·리드타임, Accuracy/Precision/Recall/F1/혼동행렬.

## 폴더 구조

```
.
├─ data/          원본 zip·추출 parquet (Git 제외, data/README.md 참고)
├─ docs/          선행연구 정리(related_work.md), 모델 목록(model_inventory.csv)
├─ notebooks/     분석 노트북 01~08
├─ report/        최종 보고서·발표 자료 PDF
├─ results/       그림(figures/)·표(tables/)
├─ scripts/       데이터 다운로드 스크립트
└─ src/hddfail/   공용 코드 (설정, 추출, 라벨, 변수, 샘플링, 모델, 평가)
```

## 결과

진행 중.

## 생성형 AI 활용

Anthropic의 **Claude**(Claude Code)를 다음 용도로 사용했습니다: 선행연구 검색·요약, 데이터 구조 확인,
분석 설계 논의(라벨 정의·분할·평가 지표), 코드 작성 보조. 설계 결정과 결과 해석은 직접 검토했습니다.

## 참고

- Backblaze, *Hard Drive Data and Stats*, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
- 선행연구 목록: [docs/related_work.md](docs/related_work.md)
