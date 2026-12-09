"""[GPU 판] 06 방식 B: 학습 기간 길이 비교.

평가 분기 Q마다, Q 직전 W개 분기만으로 LightGBM을 학습해 Q를 평가한다 (W = 1, 2, 4, 8 분기 + 가능한 전체).
- 학습 행: (Q − W분기)의 시작일 ≤ t ≤ Q 시작 − 8일 (purge)
- 평가 분기: 2025Q4, 2026Q1, 2026Q2 (전체 = 11 / 12 / 13 분기, 05 워크포워드 결과를 그대로 사용)
- 설정: 04 최종 설정 그대로. 규칙은 학습이 없어 W와 무관.

실행:  python -m hddfail_gpu.trainwindow      (조합별로 이어 쓰므로 중단 후 재실행 가능)
산출물: results_gpu/tables/train_window.csv
"""
from __future__ import annotations

import time

import pandas as pd

from hddfail import dataset, features
from hddfail_gpu import config, models
from hddfail_gpu.final import cols_for, log
from hddfail_gpu.walkforward import TABLE as WF_TABLE, load_all, quarter_rows

WINDOWS = [1, 2, 4, 8]
EVAL_Q = pd.period_range("2025Q4", "2026Q2", freq="Q")
TABLE = config.TABLE_DIR / "train_window.csv"
FIRST_Q = pd.Period("2023Q1", freq="Q")


def main():
    done = pd.read_csv(TABLE) if TABLE.exists() else pd.DataFrame(columns=["quarter", "window"])
    key = set(zip(done.quarter.astype(str), done.window.astype(int)))
    df = load_all()
    df["rule"] = dataset.rule_score(df)
    cols = cols_for("lgbm")
    log(f"data loaded: {len(df):,} rows")
    wf = pd.read_csv(WF_TABLE)
    for q in EVAL_Q:
        q0 = q.start_time.normalize()
        te = df[(df.date >= q0) & (df.date <= q.end_time.normalize())]
        n_all = (q - FIRST_Q).n
        if (str(q), n_all) not in key:   # 전체 기간 = 05 워크포워드의 같은 분기 결과
            r = wf[(wf.quarter == str(q)) & (wf.algo.isin(["lgbm", "rule"]))].assign(window=n_all)
            r["train_rows"] = len(df[df.date <= q0 - pd.Timedelta(days=8)])
            done = pd.concat([done, r], ignore_index=True)
        for w in WINDOWS:
            if (str(q), w) in key:
                continue
            t = time.time()
            tr = df[(df.date >= (q - w).start_time.normalize()) & (df.date <= q0 - pd.Timedelta(days=8))]
            m = models.make("lgbm", len(tr)).fit(features.matrix(tr, cols), tr["y"].to_numpy())
            s = m.score(features.matrix(te, cols))
            rows = [r for r in quarter_rows(q, te, {"lgbm": s}) if r["algo"] == "lgbm"]
            for r in rows:
                r.update(window=w, train_rows=len(tr), train_pos=int(tr.y.sum()))
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(TABLE, index=False)
            log(f"{q} W={w}: train {len(tr):,} rows ({tr.y.sum():,} pos) in {time.time() - t:.0f}s, AP {rows[0]['pr_auc']:.4f}")
            del tr
        done.to_csv(TABLE, index=False)
    log("all done")


if __name__ == "__main__":
    main()
