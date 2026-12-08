"""05 방식 A: 분기별 워크포워드 (규칙 vs ML).

평가 분기 Q마다 "Q 시작 전까지의 모든 데이터(2023-01~)"로 다시 학습해 Q를 평가한다 (확장 창).
- 학습 행: 기준일 t ≤ Q 시작 − 8일 (라벨 창 t ~ t+6 이 Q 시작 전에 끝나도록 purge)
- 평가 행: Q 안의 주 1회 스냅샷 (실제 비율)
- 설정: 04 최종 설정 그대로 (공통+제조사별 SMART + 7일 변화량, 실제 비율 학습), LightGBM·로지스틱 + 규칙
- 평가 분기: 2024Q1 ~ 2026Q2 (첫 분기는 1년치 학습)

실행:  python -m hddfail.walkforward        (분기별로 결과를 이어 쓰므로 중단 후 재실행 가능)
산출물: results/tables/walkforward.csv, results/cache/walkforward_scores.parquet
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from hddfail import config, dataset, features, metrics, models
from hddfail.final import CACHE, cols_for, log

ALGOS = ["lgbm", "lr"]
QUARTERS = pd.period_range("2024Q1", "2026Q2", freq="Q")
TOPN = [10, 50, 100, 500, 1000]
TABLE = config.TABLE_DIR / "walkforward.csv"


def load_all() -> pd.DataFrame:
    df = pd.concat([dataset.weekly(s) for s in ["train", "valid", "test", "real"]], ignore_index=True)
    for c in ["model", "mfr", "serial_number"]:
        df[c] = df[c].astype("category")
    return df


def quarter_rows(q, te, scores) -> list[dict]:
    y, d, rule = te.y.to_numpy(), te.date.to_numpy(), te["rule"].to_numpy()
    base = y.mean()
    common = {"quarter": str(q), "n_rows": len(te), "n_days": te.date.nunique(), "n_pos": int(y.sum()), "base_rate": base}
    rows = [{**common, "algo": "rule", **metrics.rule_point(y, rule), "alarm_rate": rule.mean()}]
    for algo, s in scores.items():
        r = {**common, "algo": algo, **metrics.evaluate(d, y, s, rule)}
        for n in TOPN:
            tp, na = metrics.topk_per_day(d, y, s, n)
            r[f"cap{n}"], r[f"prec{n}"] = tp / y.sum(), tp / na
        rows.append(r)
    for r in rows:
        r["lift"] = r["pr_auc"] / base
    return rows


def main():
    done = pd.read_csv(TABLE) if TABLE.exists() else pd.DataFrame(columns=["quarter"])
    sc_path = CACHE / "walkforward_scores.parquet"
    sc_old = pd.read_parquet(sc_path) if sc_path.exists() else None
    df = load_all()
    df["rule"] = dataset.rule_score(df)
    cols = cols_for("lgbm")
    log(f"data loaded: {len(df):,} rows")
    for q in QUARTERS:
        if str(q) in set(done.quarter.astype(str)):
            continue
        q0, q1 = q.start_time.normalize(), q.end_time.normalize()
        tr = df[df.date <= q0 - pd.Timedelta(days=8)]
        te = df[(df.date >= q0) & (df.date <= q1)]
        scores = {}
        for algo in ALGOS:
            t = time.time()
            m = models.make(algo, len(tr)).fit(features.matrix(tr, cols), tr["y"].to_numpy())
            scores[algo] = m.score(features.matrix(te, cols)).astype("float32")
            log(f"{q} {algo}: train {len(tr):,} rows ({tr.y.sum():,} pos) in {time.time() - t:.0f}s")
        rows = quarter_rows(q, te, scores)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(TABLE, index=False)
        part = te[["date", "serial_number", "mfr", "y", "rule"]].assign(quarter=str(q), **{f"s_{a}": s for a, s in scores.items()})
        sc_old = part if sc_old is None else pd.concat([sc_old, part], ignore_index=True)
        sc_old.to_parquet(sc_path, index=False)
        lg = rows[1]
        log(f"{q}: base {lg['base_rate']:.5%}, lgbm AP {lg['pr_auc']:.4f} (x{lg['lift']:.0f}), rule AP {rows[0]['pr_auc']:.4f}")
        del tr, te
    log("all done")


if __name__ == "__main__":
    main()
