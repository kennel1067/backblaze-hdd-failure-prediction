"""평가 지표. 평가 데이터는 주 1회 스냅샷(그날의 모든 디스크) → '하루 단위 순위'로 계산한다."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def pr_auc(y, s) -> float:
    return float(average_precision_score(y, s))


def topk_per_day(dates, y, s, k_per_day) -> tuple[int, int]:
    """날짜마다 점수 상위 k대에 경보 → (잡은 양성 수, 경보 수). k_per_day: 정수 또는 {날짜: k}."""
    df = pd.DataFrame({"d": np.asarray(dates), "y": np.asarray(y), "s": np.asarray(s, dtype="float64")})
    df["rank"] = df.groupby("d")["s"].rank(method="first", ascending=False)
    k = df["d"].map(k_per_day) if isinstance(k_per_day, dict) else k_per_day
    alarm = df["rank"] <= k
    return int(df.loc[alarm, "y"].sum()), int(alarm.sum())


def evaluate(dates, y, s, rule) -> dict:
    """PR-AUC, ROC-AUC, 규칙과 같은 경보 수(날짜별)에서의 재현율·정밀도."""
    y = np.asarray(y)
    k_rule = pd.Series(np.asarray(rule)).groupby(np.asarray(dates)).sum().to_dict()
    tp, n_alarm = topk_per_day(dates, y, s, k_rule)
    return {
        "pr_auc": pr_auc(y, s),
        "roc_auc": float(roc_auc_score(y, s)),
        "recall_at_rule": tp / y.sum(),
        "precision_at_rule": tp / max(n_alarm, 1),
    }


def rule_point(y, rule) -> dict:
    y, r = np.asarray(y), np.asarray(rule)
    tp = int((y & r).sum())
    return {"pr_auc": pr_auc(y, r), "roc_auc": float(roc_auc_score(y, r)),
            "recall_at_rule": tp / y.sum(), "precision_at_rule": tp / max(r.sum(), 1)}
