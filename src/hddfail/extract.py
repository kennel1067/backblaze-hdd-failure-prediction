"""원본 zip(data/raw) → 하루 1파일 parquet(data/daily).

- zip은 풀지 않고 안의 CSV를 직접 읽는다 (2023~2024 zip의 __MACOSX 찌꺼기는 무시).
- 3.5인치 HDD 데이터 디스크만 남긴다 (SSD·2.5인치 부팅용 제외, drives.py 참고).
- 필요한 열만 남기고, 열이 없는 날(2023 상반기의 위치 정보 등)은 NaN으로 채워 모든 파일의 스키마를 같게 한다.
- 이미 만든 날짜 파일은 건너뛰므로 중간에 멈춰도 다시 실행하면 이어서 진행한다.

실행:
    python -m hddfail.extract                    # 전체
    python -m hddfail.extract --start 2026-01-01 --end 2026-01-03 --workers 4
    python -m hddfail.extract --overwrite        # 다시 만들기
결과:
    data/daily/YYYY-MM-DD.parquet
    data/manifest.csv      날짜별 행 수·고장 수·원본 열 수
    data/failures.parquet  모든 고장 기록 (serial, model, mfr, date)
"""
import argparse
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from hddfail import config
from hddfail.drives import manufacturer, normalize_model

SMART_COLS = [f"smart_{k}_raw" for k in config.EXTRACT_SMART]
INT_META = ["cluster_id", "vault_id", "pod_id", "pod_slot_num"]


def list_jobs(start: str, end: str):
    jobs = []
    for name in sorted(os.listdir(config.RAW_DIR)):
        if not (name.startswith("data_Q") and name.endswith(".zip")):
            continue
        zpath = config.RAW_DIR / name
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                base = os.path.basename(member)
                if "__MACOSX" in member or not base.endswith(".csv") or base.startswith("._"):
                    continue
                day = base[:-4]
                if start <= day <= end:
                    jobs.append((str(zpath), member, day))
    return jobs


def process_day(zpath: str, member: str, day: str, overwrite: bool):
    out = config.DAILY_DIR / f"{day}.parquet"
    if out.exists() and not overwrite:
        return None
    with zipfile.ZipFile(zpath) as z:
        with z.open(member) as fh:
            header = fh.readline().decode().strip().split(",")
        wanted = [c for c in config.META_COLS + SMART_COLS if c in header]
        with z.open(member) as fh:
            df = pd.read_csv(fh, usecols=wanted, dtype={"serial_number": str, "model": str, "datacenter": str},
                             low_memory=False)
    n_source = len(df)

    df["model"] = df["model"].map(normalize_model)
    df["mfr"] = df["model"].map(manufacturer)
    df = df[df["mfr"].notna()].copy()

    for c in config.META_COLS + SMART_COLS:
        if c not in df:
            df[c] = np.nan
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["failure"] = df["failure"].astype("int8")
    df["capacity_bytes"] = pd.to_numeric(df["capacity_bytes"], errors="coerce")
    df.loc[df["capacity_bytes"] <= 0, "capacity_bytes"] = np.nan  # -1 기록 오류 → 나중에 모델 용량으로 채움
    df["datacenter"] = df["datacenter"].astype("string")
    for c in INT_META:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int32")
    for c in SMART_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")

    df = df[["date", "serial_number", "model", "mfr", "capacity_bytes", "failure",
             "datacenter", *INT_META, *SMART_COLS]]
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, out)

    return {"date": day, "n_source": n_source, "n_hdd": len(df), "n_fail": int(df["failure"].sum()),
            "n_cols_source": len(header)}


def build_summaries():
    """만들어진 daily 파일 전체에서 manifest와 고장 목록을 다시 만든다 (재실행해도 일관)."""
    import duckdb
    pattern = str(config.DAILY_DIR / "*.parquet").replace("\\", "/")
    con = duckdb.connect()
    fails = con.sql(f"SELECT date, serial_number, model, mfr FROM read_parquet('{pattern}') "
                    "WHERE failure = 1 ORDER BY date, serial_number").df()
    fails.to_parquet(config.ROOT / "data" / "failures.parquet", index=False)
    counts = con.sql(f"SELECT date, count(*) AS n_hdd, sum(failure) AS n_fail FROM read_parquet('{pattern}') "
                     "GROUP BY date ORDER BY date").df()
    return counts, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=config.DATA_START)
    ap.add_argument("--end", default=config.DATA_END)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    config.DAILY_DIR.mkdir(parents=True, exist_ok=True)
    jobs = list_jobs(args.start, args.end)
    print(f"days: {len(jobs)}  workers: {args.workers}", flush=True)

    manifest_path = config.ROOT / "data" / "manifest.csv"
    rows = [] if args.overwrite or not manifest_path.exists() else pd.read_csv(manifest_path).to_dict("records")
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_day, zp, m, d, args.overwrite) for zp, m, d in jobs]
        for f in as_completed(futs):
            res = f.result()
            done += 1
            if res is not None:
                rows.append(res)
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)}", flush=True)

    manifest = pd.DataFrame(rows).drop_duplicates("date", keep="last").sort_values("date")
    manifest.to_csv(manifest_path, index=False)
    counts, fails = build_summaries()
    print(f"daily files: {len(counts)}  HDD rows: {counts.n_hdd.sum():,}  failures: {len(fails):,}")


if __name__ == "__main__":
    main()
