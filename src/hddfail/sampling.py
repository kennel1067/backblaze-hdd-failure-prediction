"""학습 데이터 샘플링 방식. 테스트는 항상 실제 비율(주 1회 전체 스냅샷)이다.

real      : 주 1회 스냅샷의 모든 디스크 (실제 고장 비율 그대로)
down      : 양성 행 전부(매일) + 정상 디스크를 '디스크 단위'로 뽑아 정상 행 ≈ 양성의 10배
balanced  : 같은 방식으로 정상 행 ≈ 양성의 1배 (1:1)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hddfail import config

SCHEMES = {"real": None, "down": 10, "balanced": 1}


def sample_healthy_by_disk(weekly: pd.DataFrame, n_rows: int, seed: int = config.SEED) -> pd.DataFrame:
    """정상(y=0) 행을 디스크 단위로 뽑는다: 디스크를 고르면 그 디스크의 스냅샷 행을 모두 가져온다."""
    neg = weekly[weekly["y"] == 0]
    per_disk = neg.groupby("serial_number", observed=True).size()
    rng = np.random.default_rng(seed)
    order = rng.permutation(per_disk.index.to_numpy())
    cum = per_disk.loc[order].cumsum().to_numpy()
    chosen = order[: int(np.searchsorted(cum, n_rows)) + 1]
    return neg[neg["serial_number"].isin(chosen)]


def train_set(scheme: str, weekly: pd.DataFrame, pos: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    ratio = SCHEMES[scheme]
    if ratio is None:
        return weekly
    neg = sample_healthy_by_disk(weekly, ratio * len(pos), seed)
    return pd.concat([pos, neg], ignore_index=True)
