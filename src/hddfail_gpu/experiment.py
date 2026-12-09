"""[GPU 판] 03 메인 실험: 샘플링 × 변수 구성 × 7일 변화량 유무 × 알고리즘 (N=7), 테스트 구간 PR-AUC 등.

실행:
    python -m hddfail_gpu.experiment                       # 전체 조합 (이미 끝난 조합은 건너뜀)
    python -m hddfail_gpu.experiment --schemes down --algos lgbm   # 일부만
결과: results_gpu/tables/main_N7.csv (한 줄 = 한 조합)
"""
from __future__ import annotations

import argparse
import gc
import time

import numpy as np
import pandas as pd

from hddfail import dataset, features, metrics, sampling
from hddfail_gpu import config, models
from hddfail.drives import MANUFACTURERS


def fit_score(algo, fset, delta, tr, te, train_weekly):
    """학습 후 테스트 점수. per_mfr 은 제조사별로 따로 학습·예측해 합친다."""
    s = np.full(len(te), np.nan)
    groups = MANUFACTURERS if fset == "per_mfr" else [None]
    for m in groups:
        cols = features.columns(fset, delta, features.reported_cols(train_weekly, m) if m else None)
        tr_m = tr if m is None else tr[tr["mfr"] == m]
        te_mask = np.ones(len(te), bool) if m is None else (te["mfr"] == m).to_numpy()
        model = models.make(algo, len(tr_m)).fit(features.matrix(tr_m, cols), tr_m["y"].to_numpy())
        s[te_mask] = model.score(features.matrix(te[te_mask], cols))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=config.HORIZON_MAIN)
    ap.add_argument("--schemes", nargs="*", default=["down", "balanced", "real"])
    ap.add_argument("--fsets", nargs="*", default=features.FEATURE_SETS)
    ap.add_argument("--deltas", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--algos", nargs="*", default=models.ALGOS)
    args = ap.parse_args()
    N = args.horizon

    out = config.TABLE_DIR / f"main_N{N}.csv"
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["scheme", "fset", "delta", "algo"])
    keys = set(zip(done.scheme, done.fset, done.delta.astype(int), done.algo))

    t0 = time.time()
    train_w, train_p, test = dataset.weekly("train", N), dataset.positives("train", N), dataset.weekly("test", N)
    rule = dataset.rule_score(test)
    print(f"loaded in {time.time() - t0:.0f}s | train weekly {len(train_w):,} (pos {train_w.y.sum():,}) | "
          f"train positives {len(train_p):,} | test {len(test):,} (pos {test.y.sum():,})", flush=True)

    def record(row):
        nonlocal done
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(out, index=False)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    if ("-", "-", 0, "rule") not in keys:
        record({"scheme": "-", "fset": "-", "delta": 0, "algo": "rule", "n_train": 0, "n_train_pos": 0,
                "seconds": 0.0, **metrics.rule_point(test.y, rule)})

    for scheme in args.schemes:
        tr = sampling.train_set(scheme, train_w, train_p)
        for fset in args.fsets:
            for delta in args.deltas:
                for algo in args.algos:
                    sch = "-" if algo == "kmeans" else scheme   # K-means는 정상 행만 쓰므로 샘플링과 무관
                    if algo == "kmeans" and scheme != "real":
                        continue
                    if (sch, fset, delta, algo) in keys:
                        continue
                    t = time.time()
                    s = fit_score(algo, fset, bool(delta), tr, test, train_w)
                    record({"scheme": sch, "fset": fset, "delta": delta, "algo": algo,
                            "n_train": len(tr), "n_train_pos": int(tr.y.sum()), "seconds": round(time.time() - t, 1),
                            **metrics.evaluate(test.date, test.y, s, rule)})
                    keys.add((sch, fset, delta, algo))
                    gc.collect()
        del tr
        gc.collect()
    print(f"all done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
