"""변수 구성 3방식 + 7일 변화량 유무.

common          : 4사 공통 SMART + 용량
common_specific : 공통 + 제조사별 SMART(없으면 NaN) + 용량 + 제조사 원핫
per_mfr         : 제조사마다 따로 학습. 그 제조사가 보고하는 SMART(공통+제조사별) + 용량
delta=True 이면 위 SMART 중 7일 변화량 대상(config.DELTA_SMART)의 d7_ 열을 추가한다.
"""
from __future__ import annotations

import pandas as pd

from hddfail import config
from hddfail.drives import MANUFACTURERS

FEATURE_SETS = ["common", "common_specific", "per_mfr"]
COMMON = [f"smart_{k}_raw" for k in config.COMMON_SMART]
SPECIFIC = [f"smart_{k}_raw" for k in config.SPECIFIC_SMART]
MFR_DUMMIES = [f"is_{m}" for m in MANUFACTURERS]


def _with_delta(smart_cols: list[str]) -> list[str]:
    ks = {int(c.split("_")[1]) for c in smart_cols}
    return [f"d7_{k}" for k in config.DELTA_SMART if k in ks]


def reported_cols(train: pd.DataFrame, mfr: str, min_rate: float = 0.5) -> list[str]:
    """해당 제조사 디스크의 절반 이상이 보고하는 SMART 열."""
    sub = train.loc[train["mfr"] == mfr, COMMON + SPECIFIC]
    rate = sub.notna().mean()
    return [c for c in COMMON + SPECIFIC if rate[c] >= min_rate]


def columns(fset: str, delta: bool, smart_cols: list[str] | None = None) -> list[str]:
    if fset == "common":
        smart = COMMON
    elif fset == "common_specific":
        smart = COMMON + SPECIFIC
    elif fset == "per_mfr":
        smart = smart_cols  # reported_cols() 결과
    else:
        raise ValueError(fset)
    cols = smart + ["capacity_tb"] + (_with_delta(smart) if delta else [])
    if fset == "common_specific":
        cols += MFR_DUMMIES
    return cols


def matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in cols:
        if c in MFR_DUMMIES:
            X[c] = (df["mfr"].astype(str) == c[3:]).astype("float32")
        else:
            X[c] = df[c]
    return X
