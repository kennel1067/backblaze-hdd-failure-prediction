"""data/daily parquet를 읽으면서 확정된 정제 규칙을 적용하는 공용 로더.

정제 규칙
1. SMART 값이 전부 비어 있는 행 제외 (신규 설치 첫날·SMART 수집 실패, 2023~2024에만 존재, 약 0.02%).
2. 두 번 고장 기록된 디스크는 첫 고장만 인정하고, 첫 고장일 이후 행은 제외.
고장 목록(failures)은 1과 무관하게 원본 고장 기록 전체에서 만든다 → 라벨은 고장일 기준으로 정상 부여.
"""
from __future__ import annotations

from typing import Iterable

import duckdb
import pandas as pd

from hddfail import config

SMART_COLS = [f"smart_{k}_raw" for k in config.EXTRACT_SMART]


def _files(dates: Iterable) -> list[str]:
    files = []
    for d in pd.to_datetime(pd.Index(dates)).strftime("%Y-%m-%d"):
        p = config.DAILY_DIR / f"{d}.parquet"
        if p.exists():
            files.append(str(p).replace("\\", "/"))
    return files


def first_failures() -> pd.DataFrame:
    """디스크별 첫 고장일 (serial_number, fail_date, model, mfr)."""
    f = pd.read_parquet(config.ROOT / "data" / "failures.parquet")
    f["date"] = pd.to_datetime(f["date"])
    f = f.sort_values("date").drop_duplicates("serial_number", keep="first")
    return f.rename(columns={"date": "fail_date"})[["serial_number", "fail_date", "model", "mfr"]]


def clean_view(con: duckdb.DuckDBPyConnection, start: str = config.DATA_START, end: str = config.DATA_END,
               name: str = "d") -> None:
    """DuckDB 연결에 정제 규칙이 적용된 뷰를 만든다 (집계용: 전체 기간을 메모리에 올리지 않고 SQL로 처리).

    뷰에는 원본 열 + fail_date(첫 고장일, 고장 안 난 디스크는 NULL) + days_to_fail 이 추가된다.
    """
    con.register("ff_all", first_failures()[["serial_number", "fail_date"]])
    pattern = str(config.DAILY_DIR / "*.parquet").replace("\\", "/")
    any_smart = " OR ".join(f"d.{c} IS NOT NULL" for c in SMART_COLS)
    con.sql(f"""
        CREATE OR REPLACE VIEW {name} AS
        SELECT d.*, CAST(ff.fail_date AS DATE) AS fail_date,
               date_diff('day', d.date, CAST(ff.fail_date AS DATE)) AS days_to_fail
        FROM read_parquet('{pattern}') AS d
        LEFT JOIN ff_all AS ff ON d.serial_number = ff.serial_number
        WHERE d.date BETWEEN DATE '{start}' AND DATE '{end}'
          AND ({any_smart})
          AND (ff.fail_date IS NULL OR d.date <= CAST(ff.fail_date AS DATE))
    """)


def load_days(dates: Iterable, columns: list[str] | None = None, clean: bool = True) -> pd.DataFrame:
    """주어진 날짜들의 행을 읽는다. clean=True면 정제 규칙 1·2를 적용한다."""
    files = _files(dates)
    if not files:
        return pd.DataFrame()
    cols = "d.*" if columns is None else ", ".join(f"d.{c}" for c in dict.fromkeys(["date", "serial_number", *columns]))
    con = duckdb.connect()
    sql = f"SELECT {cols} FROM read_parquet({files!r}) AS d"
    if clean:
        con.register("ff", first_failures()[["serial_number", "fail_date"]])
        any_smart = " OR ".join(f"d.{c} IS NOT NULL" for c in SMART_COLS)
        sql += (" LEFT JOIN ff ON d.serial_number = ff.serial_number"
                f" WHERE ({any_smart}) AND (ff.fail_date IS NULL OR d.date <= ff.fail_date)")
    df = con.sql(sql).df()
    df["date"] = pd.to_datetime(df["date"])
    return df
