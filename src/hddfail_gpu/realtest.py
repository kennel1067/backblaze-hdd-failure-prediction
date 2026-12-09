"""[GPU 판] 08 실전 검증(2026 Q2)용 점수 생성. 그림·표는 08 노트북에서.

- 주 평가: 04의 최종 모델(학습 ~2025-06)과 검증 세트 임계값을 **그대로** 2026-04 ~ 06에 적용 (한 번만 평가)
- 보조: LightGBM을 2023-01 ~ 2026-03(학습+검증+테스트)으로 다시 학습해 같은 구간 평가
        → 최신 데이터로 다시 학습하면 얼마나 나아지나 (임계값이 없으므로 PR-AUC·규칙과 같은 경보 수 재현율로 비교)

실행:  python -m hddfail_gpu.realtest       (단계별 캐시)
산출물: results_gpu/cache/real_weekly_scores.parquet, real_daily_scores.parquet, results_gpu/models/real_lgbm_retrain.joblib
"""
from __future__ import annotations

import time

import joblib
import pandas as pd

from hddfail import dataset, features
from hddfail_gpu import config, models
from hddfail_gpu.final import ALGOS, CACHE, DAILY_ALGOS, MODEL_DIR, cols_for, log, score_frame


def load_final():
    return {a: joblib.load(MODEL_DIR / f"final_{a}.joblib") for a in ALGOS}


def retrain_lgbm():
    p = MODEL_DIR / "real_lgbm_retrain.joblib"
    if p.exists():
        return joblib.load(p)
    t = time.time()
    # 각 구간 끝 7일은 이미 purge되어 있으므로 이어 붙여도 라벨이 다음 구간을 미리 보지 않음
    tr = pd.concat([dataset.weekly(s) for s in ["train", "valid", "test"]], ignore_index=True)
    m = models.make("lgbm", len(tr)).fit(features.matrix(tr, cols_for("lgbm")), tr["y"].to_numpy())
    joblib.dump(m, p)
    log(f"retrained lgbm on {len(tr):,} rows in {time.time() - t:.0f}s")
    return m


def weekly_scores(ms, m_re):
    p = CACHE / "real_weekly_scores.parquet"
    if p.exists():
        return
    real = dataset.weekly("real")
    log(f"real weekly: {len(real):,} rows, {real.y.sum():,} positives")
    res = score_frame(ms, real)
    res["s_lgbm_retrain"] = m_re.score(features.matrix(real, cols_for("lgbm"))).astype("float32")
    res.to_parquet(p, index=False)
    log("real weekly scores saved")


def daily_scores(ms):
    """2026 Q2 '매일' 전체 디스크 점수 (디스크 단위 재현율·리드타임용)."""
    p = CACHE / "real_daily_scores.parquet"
    if p.exists():
        return
    start, end = config.SPLITS["real"]
    last = pd.Timestamp(end) - pd.Timedelta(days=config.HORIZON_MAIN)
    con = dataset._connect()
    parts = []
    for m0 in pd.date_range(start, last, freq="MS"):
        m1 = min(m0 + pd.offsets.MonthEnd(0), last)
        t = time.time()
        df = dataset._query(con, f"date BETWEEN DATE '{m0:%Y-%m-%d}' AND DATE '{m1:%Y-%m-%d}'", config.HORIZON_MAIN)
        parts.append(score_frame(ms, df, DAILY_ALGOS))
        log(f"daily scores {m0:%Y-%m}: {len(df):,} rows in {time.time() - t:.0f}s")
        del df
    pd.concat(parts, ignore_index=True).to_parquet(p, index=False)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    ms = load_final()
    m_re = retrain_lgbm()
    weekly_scores(ms, m_re)
    daily_scores(ms)
    log("all done")


if __name__ == "__main__":
    main()
