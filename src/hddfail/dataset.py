"""모델 학습·평가용 데이터셋 조립 (라벨 + 7일 변화량).

- 라벨: 기준일 t 행은 그 디스크의 첫 고장일 d 가 t ≤ d < t+N 이면 1.
- purge: 각 구간의 마지막 N일 행은 쓰지 않는다 (라벨이 다음 구간의 고장을 미리 보지 않도록).
- 7일 변화량: 같은 디스크의 t-7일 값과의 차이. 7일 전 행이 없으면 NaN.
- 행 종류
    weekly    : 구간 안에서 7일마다 그날의 '모든' 디스크 (실제 비율, 모든 평가와 '실제 비율' 학습에 사용)
    positives : 구간 안의 양성 행 전부(매일) — 다운샘플링·1:1 학습용
결과는 data/processed/ 에 parquet로 캐시한다.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from hddfail import config
from hddfail.data import SMART_COLS, clean_view

PROC = config.ROOT / "data" / "processed"
DELTA_COLS = [f"smart_{k}_raw" for k in config.DELTA_SMART]


def snapshot_dates(start: str, end: str, horizon: int) -> list[pd.Timestamp]:
    """start 이후 첫 월요일부터 7일 간격, 구간 끝에서 horizon 일은 제외(purge)."""
    s = pd.Timestamp(start)
    s += pd.Timedelta(days=(7 - s.weekday()) % 7)
    last = pd.Timestamp(end) - pd.Timedelta(days=horizon)
    return list(pd.date_range(s, last, freq="7D"))


def _query(con, where: str, horizon: int) -> pd.DataFrame:
    sel = ", ".join(f"a.{c}" for c in SMART_COLS)
    deltas = ", ".join(f"a.{c} - b.{c} AS d7_{c.split('_')[1]}" for c in DELTA_COLS)
    bcols = ", ".join(["serial_number", "date", *DELTA_COLS])
    sql = f"""
        WITH a AS (SELECT * FROM d WHERE {where}),
             b AS (SELECT {bcols} FROM d WHERE date IN (SELECT DISTINCT date - INTERVAL 7 DAY FROM a))
        SELECT a.date, a.serial_number, a.model, a.mfr, a.capacity_bytes / 1e12 AS capacity_tb,
               a.days_to_fail, CAST(coalesce(a.days_to_fail BETWEEN 0 AND {horizon - 1}, false) AS TINYINT) AS y,
               {sel}, {deltas}
        FROM a LEFT JOIN b ON a.serial_number = b.serial_number AND b.date = a.date - INTERVAL 7 DAY"""
    df = con.sql(sql).df()
    df["date"] = pd.to_datetime(df["date"])
    fcols = [c for c in df.columns if c.startswith(("smart_", "d7_"))] + ["capacity_tb"]
    df[fcols] = df[fcols].astype("float32")
    for c in ["model", "mfr", "serial_number"]:
        df[c] = df[c].astype("category")
    return df


def _connect():
    con = duckdb.connect()
    con.sql("SET enable_progress_bar = false")
    con.sql("SET preserve_insertion_order = false")
    clean_view(con, name="d")
    return con


def weekly(split: str, horizon: int = config.HORIZON_MAIN, refresh: bool = False) -> pd.DataFrame:
    path = PROC / f"weekly_{split}_N{horizon}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    start, end = config.SPLITS[split]
    dates = snapshot_dates(start, end, horizon)
    dl = ", ".join(f"DATE '{d:%Y-%m-%d}'" for d in dates)
    df = _query(_connect(), f"date IN ({dl})", horizon)
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def positives(split: str, horizon: int = config.HORIZON_MAIN, refresh: bool = False) -> pd.DataFrame:
    path = PROC / f"positives_{split}_N{horizon}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    start, end = config.SPLITS[split]
    last = pd.Timestamp(end) - pd.Timedelta(days=horizon)
    where = (f"date BETWEEN DATE '{start}' AND DATE '{last:%Y-%m-%d}' "
             f"AND days_to_fail BETWEEN 0 AND {horizon - 1}")
    df = _query(_connect(), where, horizon)
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Backblaze 현장 규칙: SMART 5·187·188·197·198 중 하나라도 > 0 이면 1."""
    cols = [f"smart_{k}_raw" for k in config.RULE_SMART]
    return (df[cols].fillna(0) > 0).any(axis=1).to_numpy().astype("int8")
