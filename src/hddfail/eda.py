"""EDA용 집계 쿼리. 3.7억 행을 메모리에 올리지 않고 DuckDB로 집계한 뒤 작은 표만 돌려준다.

결과는 results/cache/ 에 저장해 두고, 다시 부르면 캐시를 읽는다 (refresh=True 로 다시 계산).
EDA 판단은 학습 구간(config.SPLITS['train'])에서만 한다 → 테스트 구간을 미리 보지 않기 위함.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from hddfail import config
from hddfail.data import clean_view

CACHE = config.RESULTS_DIR / "cache"
TRAIN_START, TRAIN_END = config.SPLITS["train"]
STAT_SMART = sorted(set(config.COMMON_SMART + config.RULE_SMART))


def connect() -> duckdb.DuckDBPyConnection:
    """전체 기간 뷰 d, 학습 구간 뷰 tr 이 준비된 연결."""
    con = duckdb.connect()
    con.sql("SET preserve_insertion_order = false")
    con.sql("SET enable_progress_bar = false")
    clean_view(con, name="d")
    clean_view(con, TRAIN_START, TRAIN_END, name="tr")
    return con


def _cached(name: str, sql_or_fn, con, refresh: bool) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    df = con.sql(sql_or_fn).df() if isinstance(sql_or_fn, str) else sql_or_fn(con)
    df.to_parquet(path, index=False)
    return df


def _rule_expr(alias: str = "") -> str:
    p = f"{alias}." if alias else ""
    return "(" + " OR ".join(f"coalesce({p}smart_{k}_raw, 0) > 0" for k in config.RULE_SMART) + ")"


# ---------------------------------------------------------------- 01 개요 (전체 기간)
def daily_counts(con, refresh=False):
    return _cached("daily_counts", """
        SELECT date, mfr, count(*) AS n_disks, sum(failure) AS n_fail
        FROM d GROUP BY 1, 2 ORDER BY 1, 2""", con, refresh)


def model_table(con, refresh=False):
    df = _cached("model_table", """
        SELECT mfr, model, min(date) AS first_date, max(date) AS last_date,
               count(*) AS disk_days, sum(failure) AS fails,
               round(median(capacity_bytes) / 1e12, 1) AS capacity_tb
        FROM d GROUP BY 1, 2""", con, refresh)
    df["afr_pct"] = 100 * df["fails"] / df["disk_days"] * 365
    df["avg_disks"] = df["disk_days"] / ((pd.to_datetime(df.last_date) - pd.to_datetime(df.first_date)).dt.days + 1)
    return df.sort_values(["mfr", "disk_days"], ascending=[True, False])


# ---------------------------------------------------------------- 02 EDA (학습 구간)
def smart_stats(con, refresh=False):
    """고장 7일 이내 행 vs 정상 행(주 1회 스냅샷, 30일 안에 고장 없음)의 SMART 기술통계."""
    aggs = []
    for k in STAT_SMART:
        c = f"smart_{k}_raw"
        aggs += [f"count({c}) AS n__{k}", f"avg(CASE WHEN {c} > 0 THEN 1.0 ELSE 0 END) FILTER (WHERE {c} IS NOT NULL) AS nonzero__{k}",
                 f"avg({c}) AS mean__{k}", f"quantile_cont({c}, 0.5) AS median__{k}",
                 f"quantile_cont({c}, 0.99) AS p99__{k}", f"max({c}) AS max__{k}"]
    sql = f"""
        SELECT grp, {', '.join(aggs)} FROM (
            SELECT *, CASE WHEN days_to_fail BETWEEN 0 AND {config.HORIZON_MAIN - 1} AND fail_date <= DATE '{TRAIN_END}'
                           THEN '고장 7일 이내' ELSE '정상' END AS grp
            FROM tr
            WHERE (days_to_fail BETWEEN 0 AND {config.HORIZON_MAIN - 1} AND fail_date <= DATE '{TRAIN_END}')
               OR (dayofweek(date) = 1 AND (days_to_fail IS NULL OR days_to_fail > 30)))
        GROUP BY grp"""
    wide = _cached("smart_stats", sql, con, refresh)
    long = wide.melt(id_vars="grp")
    long[["stat", "smart"]] = long["variable"].str.split("__", expand=True)
    return long.pivot_table(index=["smart", "grp"], columns="stat", values="value").reset_index() \
        .assign(smart=lambda x: x.smart.astype(int)).sort_values(["smart", "grp"])


def missing_by_mfr(con, refresh=False):
    """제조사별 SMART 보고율 (주 1회 스냅샷 기준)."""
    cols = [f"avg(CASE WHEN smart_{k}_raw IS NOT NULL THEN 1.0 ELSE 0 END) AS s{k}" for k in config.EXTRACT_SMART]
    return _cached("missing_by_mfr", f"SELECT mfr, {', '.join(cols)} FROM tr WHERE dayofweek(date) = 1 GROUP BY mfr",
                   con, refresh)


def failure_trajectory(con, refresh=False):
    """학습 구간 안에서 고장 난 디스크의 고장 30일 전~당일 SMART 변화 (제조사별)."""
    cols = ", ".join(f"avg(CASE WHEN coalesce(smart_{k}_raw, 0) > 0 THEN 1.0 ELSE 0 END) AS nz{k}"
                     for k in [*config.RULE_SMART, 199])
    sql = f"""
        SELECT days_to_fail, mfr, count(*) AS n, {cols},
               avg(CASE WHEN {_rule_expr()} THEN 1.0 ELSE 0 END) AS rule_signal,
               avg(ln(1 + coalesce(smart_5_raw, 0))) AS log_smart5,
               avg(ln(1 + coalesce(smart_197_raw, 0))) AS log_smart197
        FROM tr WHERE fail_date <= DATE '{TRAIN_END}' AND days_to_fail BETWEEN 0 AND 30
        GROUP BY 1, 2 ORDER BY 1, 2"""
    return _cached("failure_trajectory", sql, con, refresh)


def healthy_signal_rate(con, refresh=False):
    """정상 디스크(30일 안에 고장 없음)에서 규칙 신호가 켜져 있는 비율 = 규칙의 헛경보 수준 (주 1회 스냅샷)."""
    sql = f"""
        SELECT mfr, count(*) AS n, avg(CASE WHEN {_rule_expr()} THEN 1.0 ELSE 0 END) AS rule_signal
        FROM tr WHERE dayofweek(date) = 1 AND (days_to_fail IS NULL OR days_to_fail > 30)
        GROUP BY mfr"""
    return _cached("healthy_signal_rate", sql, con, refresh)


def corr_sample(con, refresh=False):
    """상관분석용 표본: 고장 7일 이내 행 전부 + 정상 디스크 약 0.5% (디스크 단위, 주 1회 스냅샷)."""
    cols = ", ".join(f"smart_{k}_raw" for k in STAT_SMART)
    sql = f"""
        SELECT mfr, capacity_bytes / 1e12 AS capacity_tb, {cols},
               CASE WHEN days_to_fail BETWEEN 0 AND {config.HORIZON_MAIN - 1} THEN 1 ELSE 0 END AS y7
        FROM tr
        WHERE (days_to_fail BETWEEN 0 AND {config.HORIZON_MAIN - 1} AND fail_date <= DATE '{TRAIN_END}')
           OR (dayofweek(date) = 1 AND hash(serial_number) % 200 = 0
               AND (days_to_fail IS NULL OR days_to_fail >= {config.HORIZON_MAIN}))"""
    return _cached("corr_sample", sql, con, refresh)


def afr_by_age(con, refresh=False):
    """가동 시간(SMART 9) 반년 구간별 연 고장률."""
    sql = """
        SELECT mfr, floor(smart_9_raw / 24 / 365 * 2) / 2 AS age_years, count(*) AS disk_days, sum(failure) AS fails
        FROM tr WHERE smart_9_raw BETWEEN 0 AND 24 * 365 * 12 GROUP BY 1, 2 ORDER BY 1, 2"""
    df = _cached("afr_by_age", sql, con, refresh)
    df["afr_pct"] = 100 * df.fails / df.disk_days * 365
    return df


def afr_by_temp(con, refresh=False):
    """온도(SMART 194) 2도 구간별 연 고장률."""
    sql = """
        SELECT mfr, floor(smart_194_raw / 2) * 2 AS temp_c, count(*) AS disk_days, sum(failure) AS fails
        FROM tr WHERE smart_194_raw BETWEEN 10 AND 70 GROUP BY 1, 2 ORDER BY 1, 2"""
    df = _cached("afr_by_temp", sql, con, refresh)
    df["afr_pct"] = 100 * df.fails / df.disk_days * 365
    return df


def server_failures(con, refresh=False):
    """서버(vault_id + pod_id) × 모델 단위 디스크-일 수와 고장 수 (위치 정보가 있는 2023-07 이후 학습 구간)."""
    sql = """
        SELECT vault_id, pod_id, model, any_value(mfr) AS mfr, count(*) AS disk_days, sum(failure) AS fails
        FROM tr WHERE vault_id IS NOT NULL AND pod_id IS NOT NULL GROUP BY 1, 2, 3"""
    return _cached("server_failures", sql, con, refresh)
