# data/

이 폴더의 내용은 용량 때문에 Git에 올리지 않습니다(`.gitignore`). 이 안내 파일만 저장소에 포함됩니다.

| 폴더 | 내용 | 만드는 방법 |
|---|---|---|
| `raw/` | Backblaze Drive Stats 분기별 원본 zip (`data_Q1_2023.zip` ~ `data_Q2_2026.zip`, 14개, 약 16GB) | `python scripts/download_data.py` |
| `daily/` | HDD 데이터 디스크만 남기고 필요한 열만 추린 하루 1파일 parquet (약 15GB) | `python -m hddfail.extract` |
| `manifest.csv` | 날짜별 원본 행 수, HDD 행 수, 고장 수, 원본 열 수 | 위와 함께 생성 |
| `failures.parquet` | 전체 고장 기록 (date, serial_number, model, mfr) | 위와 함께 생성 |

zip은 풀지 않아도 됩니다. 추출 스크립트가 zip 안의 CSV를 직접 읽습니다.
