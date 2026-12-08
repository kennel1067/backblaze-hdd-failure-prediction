"""07 추가 실험: K-means 군집 기반 언더샘플링 vs 무작위 언더샘플링.

03에서 다운샘플링(10:1)·1:1은 정상 디스크를 '무작위로' 골랐다. 정상 디스크는 대부분 오류 카운터가 0인
비슷한 행이라, 무작위로 뽑으면 드물지만 헷갈리는 정상 행(오류 카운터가 0이 아닌 정상 디스크 등)이 거의 안 뽑힌다.
군집 기반 언더샘플링은 정상 행을 K-means로 군집화한 뒤 군집별로 뽑아 이런 행도 충분히 들어가게 한다.

정상 행 뽑는 방식 (양성은 모두 같음: 학습 구간 양성 행 전부 = positives_train)
    random_disk   : 03과 같음. 디스크 단위 무작위
    random_row    : 행 단위 무작위 (군집 방식과 같은 '행 단위'의 대조군)
    cluster_prop  : 군집 크기에 비례해 군집마다 무작위 (층화 추출)
    cluster_equal : 군집마다 같은 수 (작은 군집은 전부, 남는 몫은 다른 군집에 재배분)
비율 10:1 / 1:1, 알고리즘 LightGBM·로지스틱·랜덤 포레스트, 시드 3개 → 테스트(실제 비율) PR-AUC.
설정: 공통+제조사별 SMART + 7일 변화량 (03 최고). 군집용 변수: 공통 SMART + 7일 변화량 (부호 유지 log → 중앙값 대체 → 표준화).

실행:  python -m hddfail.kmeans_sampling
산출물: results/tables/kmeans_sampling.csv, kmeans_clusters.csv, results/cache/kmeans_labels.parquet
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.pipeline import make_pipeline

from hddfail import config, dataset, features, metrics, models, sampling
from hddfail.final import CACHE, cols_for, log
from hddfail.models import _prep

K = 12
SEEDS = [42, 43, 44]
METHODS = ["random_disk", "random_row", "cluster_prop", "cluster_equal"]
RATIOS = {"down": 10, "balanced": 1}
ALGOS = ["lgbm", "lr", "rf"]
CLUSTER_COLS = features.columns("common", True)
TABLE = config.TABLE_DIR / "kmeans_sampling.csv"


def fit_clusters(train_w, pos):
    """정상 행 100만 개로 K-means 학습 → 학습 구간 모든 정상 행과 양성 행에 군집 번호."""
    p = CACHE / "kmeans_labels.parquet"
    neg_idx = np.flatnonzero(train_w.y.to_numpy() == 0)
    if p.exists():
        lab = pd.read_parquet(p)
        return lab.neg_cluster.to_numpy(), pd.read_parquet(CACHE / "kmeans_pos_labels.parquet").cluster.to_numpy()
    t = time.time()
    rng = np.random.default_rng(config.SEED)
    fit_idx = rng.choice(neg_idx, 1_000_000, replace=False)
    prep = make_pipeline(*_prep()).fit(features.matrix(train_w.iloc[fit_idx], CLUSTER_COLS))
    Xf = prep.transform(features.matrix(train_w.iloc[fit_idx], CLUSTER_COLS))
    # 군집 수 참고용 엘보 곡선 (20만 행)
    sub = Xf[rng.choice(len(Xf), 200_000, replace=False)]
    elbow = [{"k": k, "inertia": MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=3, random_state=config.SEED).fit(sub).inertia_}
             for k in [2, 4, 6, 8, 10, 12, 16, 20, 30]]
    pd.DataFrame(elbow).to_csv(config.TABLE_DIR / "kmeans_elbow.csv", index=False)
    km = MiniBatchKMeans(n_clusters=K, batch_size=8192, n_init=5, random_state=config.SEED)
    km.fit(Xf)

    def assign(df):
        out = np.empty(len(df), dtype="int16")
        for s in range(0, len(df), 2_000_000):
            out[s:s + 2_000_000] = km.predict(prep.transform(features.matrix(df.iloc[s:s + 2_000_000], CLUSTER_COLS)))
        return out
    neg_lab = assign(train_w.iloc[neg_idx])
    pos_lab = assign(pos)
    pd.DataFrame({"neg_cluster": neg_lab}).to_parquet(p, index=False)
    pd.DataFrame({"cluster": pos_lab}).to_parquet(CACHE / "kmeans_pos_labels.parquet", index=False)
    log(f"k-means fit + assign in {time.time() - t:.0f}s")
    return neg_lab, pos_lab


def cluster_profile(train_w, neg, neg_lab, pos, pos_lab):
    p = config.TABLE_DIR / "kmeans_clusters.csv"
    if p.exists():
        return
    rule_neg = dataset.rule_score(neg)
    pw = train_w[train_w.y == 1]   # 주 1회 스냅샷의 양성 (실제 비율 기준 고장률 계산용)
    rows = []
    for c in range(K):
        m = neg_lab == c
        g = neg[m]
        rows.append({"cluster": c, "healthy_rows": int(m.sum()), "healthy_share": m.mean(),
                     "pos_rows_daily": int((pos_lab == c).sum()),
                     "rule_signal_rate": rule_neg[m].mean(),
                     **{f"median_{k}": g[k].median() for k in ["smart_9_raw", "smart_194_raw", "capacity_tb"]},
                     **{f"nonzero_{k}": (g[k].fillna(0) != 0).mean() for k in ["smart_5_raw", "smart_187_raw", "smart_197_raw", "d7_5", "d7_197"]},
                     "top_mfr": g.mfr.astype(str).value_counts().idxmax(), "top_mfr_share": g.mfr.astype(str).value_counts(normalize=True).iloc[0]})
    prof = pd.DataFrame(rows)
    prof["pos_share"] = prof.pos_rows_daily / prof.pos_rows_daily.sum()
    prof["pos_per_10k_healthy"] = prof.pos_rows_daily / prof.healthy_rows * 1e4
    prof.to_csv(p, index=False)


def sample_neg(method, neg, neg_lab, n, seed):
    rng = np.random.default_rng(seed)
    if method == "random_disk":
        return sampling.sample_healthy_by_disk(neg, n, seed)
    if method == "random_row":
        return neg.iloc[rng.choice(len(neg), n, replace=False)]
    sizes = np.bincount(neg_lab, minlength=K)
    if method == "cluster_prop":
        quota = np.floor(sizes / sizes.sum() * n).astype(int)
    else:  # cluster_equal: 작은 군집은 전부, 남는 몫은 큰 군집에 균등 재배분
        quota, left, open_ = np.zeros(K, int), n, list(range(K))
        while left > 0 and open_:
            share = left // len(open_)
            if share == 0:
                break
            for c in list(open_):
                take = min(share, sizes[c] - quota[c])
                quota[c] += take
                left -= take
                if quota[c] >= sizes[c]:
                    open_.remove(c)
    idx = np.concatenate([rng.choice(np.flatnonzero(neg_lab == c), quota[c], replace=False) for c in range(K) if quota[c] > 0])
    return neg.iloc[idx]


def main():
    done = pd.read_csv(TABLE) if TABLE.exists() else pd.DataFrame(columns=["method", "ratio", "algo", "seed"])
    keys = set(zip(done.method, done.ratio, done.algo, done.seed.astype(int)))
    train_w, pos, test = dataset.weekly("train"), dataset.positives("train"), dataset.weekly("test")
    rule = dataset.rule_score(test)
    log(f"loaded: train weekly {len(train_w):,}, positives {len(pos):,}, test {len(test):,}")
    neg_lab, pos_lab = fit_clusters(train_w, pos)
    neg = train_w[train_w.y == 0]
    cluster_profile(train_w, neg, neg_lab, pos, pos_lab)
    cols = cols_for("lgbm")
    X_te = features.matrix(test, cols)
    for ratio_name, ratio in RATIOS.items():
        for method in METHODS:
            for seed in SEEDS:
                negs = sample_neg(method, neg, neg_lab, ratio * len(pos), seed)
                tr = pd.concat([pos, negs], ignore_index=True)
                # 뽑힌 정상 행 중 '규칙 신호가 있는' 비율 (헷갈리는 정상 행이 얼마나 들어갔나)
                hard = float(dataset.rule_score(negs).mean())
                for algo in ALGOS:
                    if (method, ratio_name, algo, seed) in keys:
                        continue
                    t = time.time()
                    m = models.make(algo, len(tr), seed).fit(features.matrix(tr, cols), tr["y"].to_numpy())
                    s = m.score(X_te)
                    row = {"method": method, "ratio": ratio_name, "algo": algo, "seed": seed, "n_train": len(tr),
                           "neg_rule_signal_rate": hard, "seconds": round(time.time() - t, 1),
                           **metrics.evaluate(test.date, test.y, s, rule)}
                    for n in [100, 1000]:
                        row[f"cap{n}"] = metrics.topk_per_day(test.date, test.y, s, n)[0] / test.y.sum()
                    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                    done.to_csv(TABLE, index=False)
                    log(f"{ratio_name} {method} seed{seed} {algo}: AP {row['pr_auc']:.4f} ({row['seconds']}s)")
    log("all done")


if __name__ == "__main__":
    main()
