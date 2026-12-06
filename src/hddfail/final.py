"""04 최종 평가용 산출물 생성 (무거운 계산은 여기서, 그림·표는 04 노트북에서).

최종 설정: 실제 비율 학습 + 공통+제조사별 SMART + 7일 변화량 (03 메인 실험 최고).
비교 모델: 같은 설정의 LightGBM·랜덤 포레스트·로지스틱 회귀, K-means(03에서 가장 좋았던 common·변화량 없음), 규칙.

실행:  python -m hddfail.final            (단계별 캐시: 이미 만든 산출물은 건너뜀)
산출물: results/models/*.joblib, results/cache/final_*.parquet, results/tables/final_*.csv / .json
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd

from hddfail import config, dataset, features, metrics, models

FSET, DELTA = "common_specific", True
KM_FSET, KM_DELTA = "common", False
ALGOS = ["lgbm", "rf", "lr", "kmeans"]
MODEL_DIR = config.RESULTS_DIR / "models"
CACHE = config.RESULTS_DIR / "cache"
DAILY_ALGOS = ["lgbm", "lr"]   # 매일 전체 디스크 평가(리드타임·디스크 단위 재현율)는 두 모델만


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cols_for(algo):
    return features.columns(KM_FSET, KM_DELTA) if algo == "kmeans" else features.columns(FSET, DELTA)


def train_models(train):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for algo in ALGOS:
        p = MODEL_DIR / f"final_{algo}.joblib"
        if p.exists():
            out[algo] = joblib.load(p)
            continue
        t = time.time()
        cols = cols_for(algo)
        out[algo] = models.make(algo, len(train)).fit(features.matrix(train, cols), train["y"].to_numpy())
        joblib.dump(out[algo], p)
        log(f"trained {algo} in {time.time() - t:.0f}s")
    return out


def score_frame(ms, df, algos=ALGOS):
    res = df[["date", "serial_number", "mfr", "model", "y", "days_to_fail"]].copy()
    res["rule"] = dataset.rule_score(df)
    for algo in algos:
        res[f"s_{algo}"] = ms[algo].score(features.matrix(df, cols_for(algo))).astype("float32")
    return res


def thresholds(ms, valid):
    """검증 세트에서 임계값 결정: (1) 규칙과 같은 경보 비율, (2) 하루 100대 예산."""
    p = config.TABLE_DIR / "final_thresholds.json"
    if p.exists():
        return json.loads(p.read_text())
    v = score_frame(ms, valid)
    rule_rate = v["rule"].mean()
    per_day = v.groupby("date").size().mean()
    th = {"rule_alarm_rate_valid": float(rule_rate), "disks_per_day_valid": float(per_day)}
    for algo in ALGOS:
        s = v[f"s_{algo}"]
        th[f"{algo}_rule_matched"] = float(s.quantile(1 - rule_rate))
        th[f"{algo}_budget100"] = float(s.quantile(1 - 100 / per_day))
    p.write_text(json.dumps(th, indent=2))
    return th


def daily_test_scores(ms):
    """테스트 구간 '매일' 모든 디스크 점수 (월 단위로 나눠 계산해 메모리 절약)."""
    p = CACHE / "final_test_daily_scores.parquet"
    if p.exists():
        return
    start, end = config.SPLITS["test"]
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


def importance(ms, test):
    p = config.TABLE_DIR / "final_importance.csv"
    if p.exists():
        return
    from sklearn.inspection import permutation_importance
    cols = cols_for("lgbm")
    lgbm = ms["lgbm"].m
    gain = pd.Series(lgbm.booster_.feature_importance("gain"), index=cols)
    rng = np.random.default_rng(config.SEED)
    idx = np.r_[np.flatnonzero(test.y == 1), rng.choice(np.flatnonzero(test.y == 0), 300_000, replace=False)]
    sub = test.iloc[idx]
    X, y = features.matrix(sub, cols), sub["y"].to_numpy()
    t = time.time()
    perm = permutation_importance(lgbm, X, y, scoring="average_precision", n_repeats=5, random_state=config.SEED, n_jobs=1)
    log(f"permutation importance in {time.time() - t:.0f}s")
    imp = pd.DataFrame({"feature": cols, "gain": gain.values, "gain_share": gain.values / gain.sum(),
                        "perm_mean": perm.importances_mean, "perm_std": perm.importances_std})
    imp.sort_values("perm_mean", ascending=False).to_csv(p, index=False)
    # SHAP (LightGBM 내장 기여도 계산 = TreeSHAP)
    s_idx = np.r_[np.flatnonzero(sub.y == 1)[:5000], rng.choice(np.flatnonzero(sub.y == 0), 15_000, replace=False)]
    Xs = X.iloc[s_idx]
    contrib = lgbm.booster_.predict(Xs, pred_contrib=True)[:, :-1]
    pd.DataFrame(contrib, columns=cols).to_parquet(CACHE / "final_shap_values.parquet", index=False)
    Xs.reset_index(drop=True).to_parquet(CACHE / "final_shap_X.parquet", index=False)


def model_name_variant(train, test, rule):
    """디스크 모델명(model)을 범주형 변수로 추가했을 때 (LightGBM)."""
    p = config.TABLE_DIR / "final_model_name_variant.csv"
    if p.exists():
        return
    cols = cols_for("lgbm")
    cats = pd.CategoricalDtype(sorted(train["model"].astype(str).unique()))
    def X(df):
        x = features.matrix(df, cols)
        x["model_name"] = df["model"].astype(str).astype(cats)
        return x
    t = time.time()
    m = models.make("lgbm", len(train)).fit(X(train), train["y"].to_numpy())
    s = m.score(X(test))
    unseen = ~test["model"].astype(str).isin(cats.categories)
    row = {"variant": "lgbm + model_name", **metrics.evaluate(test.date, test.y, s, rule),
           "test_rows_unseen_model": float(unseen.mean()), "seconds": round(time.time() - t)}
    pd.DataFrame([row]).to_csv(p, index=False)
    log(f"model-name variant: {row}")


def horizons():
    """N = 1 / 7 / 30 비교 (최적 설정 LightGBM + 규칙)."""
    p = config.TABLE_DIR / "final_horizons.csv"
    done = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["N"])
    for N in config.HORIZONS:
        if N in set(done.N):
            continue
        t = time.time()
        tr, te = dataset.weekly("train", N), dataset.weekly("test", N)
        rule = dataset.rule_score(te)
        cols = cols_for("lgbm")
        if N == config.HORIZON_MAIN and (MODEL_DIR / "final_lgbm.joblib").exists():
            m = joblib.load(MODEL_DIR / "final_lgbm.joblib")
        else:
            m = models.make("lgbm", len(tr)).fit(features.matrix(tr, cols), tr["y"].to_numpy())
        s = m.score(features.matrix(te, cols))
        base = te.y.mean()
        rows = [{"N": N, "algo": "lgbm", "base_rate": base, **metrics.evaluate(te.date, te.y, s, rule)},
                {"N": N, "algo": "rule", "base_rate": base, **metrics.rule_point(te.y, rule)}]
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(p, index=False)
        log(f"horizon N={N} in {time.time() - t:.0f}s: lgbm AP={rows[0]['pr_auc']:.4f}, rule AP={rows[1]['pr_auc']:.4f}")
        del tr, te


def main():
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    train, valid, test = dataset.weekly("train"), dataset.weekly("valid"), dataset.weekly("test")
    log("data loaded")
    ms = train_models(train)
    thresholds(ms, valid)
    p = CACHE / "final_test_weekly_scores.parquet"
    if not p.exists():
        score_frame(ms, test).to_parquet(p, index=False)
        log("weekly test scores saved")
    importance(ms, test)
    model_name_variant(train, test, dataset.rule_score(test))
    del valid
    daily_test_scores(ms)
    del train, test
    horizons()
    log("all done")


if __name__ == "__main__":
    main()
