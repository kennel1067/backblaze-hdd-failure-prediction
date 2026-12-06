"""경로·기간·변수 목록 등 모든 실험이 공유하는 설정.

경로는 저장소 루트 기준 상대 경로로만 정의한다(개인 PC 경로를 코드에 넣지 않음).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DAILY_DIR = ROOT / "data" / "daily"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

# ---- 데이터 범위 ----
DATA_START = "2023-01-01"
DATA_END = "2026-06-30"

# ---- 메인 분할 (경계마다 N일 purge) ----
SPLITS = {
    "train": ("2023-01-01", "2025-06-30"),
    "valid": ("2025-07-01", "2025-09-30"),
    "test": ("2025-10-01", "2026-03-31"),
    "real": ("2026-04-01", "2026-06-30"),  # 최종 모델로 한 번만 사용
}

# ---- 예측 기간 ----
HORIZON_MAIN = 7
HORIZONS = [1, 7, 30]

# ---- Backblaze 현장 규칙: 아래 SMART raw 중 하나라도 > 0 이면 위험 ----
RULE_SMART = [5, 187, 188, 197, 198]

# ---- 4사 공통으로 보고되는 SMART (Seagate 1·7 raw는 비트 묶음이라 제외) ----
COMMON_SMART = [3, 4, 5, 9, 10, 12, 192, 193, 194, 197, 198, 199]

# ---- 제조사별로만 보고되는 SMART (변수 구성 2·3에서 사용, 없으면 NaN 유지) ----
SPECIFIC_SMART = [2, 8, 22, 23, 24, 187, 188, 189, 190, 191, 195, 196, 220, 222, 223, 224, 226, 240, 241, 242]

# ---- 7일 변화량을 계산할 오류 카운터 ----
DELTA_SMART = [5, 10, 187, 188, 197, 198, 199]
DELTA_DAYS = 7

# ---- 추출할 SMART raw (위 목록 전부 + 참고용 1·7). 재추출을 피하려고 조금 넉넉히 뽑음 ----
EXTRACT_SMART = sorted(set(COMMON_SMART + SPECIFIC_SMART + RULE_SMART + DELTA_SMART + [1, 7]))

# ---- 추출할 메타데이터 ----
META_COLS = ["date", "serial_number", "model", "capacity_bytes", "failure",
             "datacenter", "cluster_id", "vault_id", "pod_id", "pod_slot_num"]

# ---- 하루 점검 예산 (상위 N대 포착률) ----
TOP_N = [10, 50, 100, 500, 1000]

SEED = 42
