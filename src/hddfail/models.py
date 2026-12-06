"""모델 정의. 모든 모델은 fit(X, y) / score(X) (클수록 위험) 인터페이스를 따른다.

rule    : Backblaze 현장 규칙 (dataset.rule_score) — 학습 없음
kmeans  : 정상 행만으로 군집 → 가장 가까운 군집 중심까지 거리 = 이상 점수 (비지도)
lr      : 로지스틱 회귀 (부호 유지 log 변환 → 중앙값 대체 + 결측 표시 → 표준화)
rf      : 랜덤 포레스트 (NaN 그대로)
lgbm    : LightGBM (NaN 그대로)
"""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from hddfail import config

ALGOS = ["kmeans", "lr", "rf", "lgbm"]


def signed_log1p(X):
    X = np.asarray(X, dtype="float64")
    return np.sign(X) * np.log1p(np.abs(X))


def _prep():
    return [FunctionTransformer(signed_log1p, feature_names_out="one-to-one"),
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler()]


class Classifier:
    def __init__(self, algo: str, n_train: int, seed: int = config.SEED):
        if algo == "lr":
            self.m = make_pipeline(*_prep(), LogisticRegression(max_iter=500, C=1.0))
        elif algo == "rf":
            self.m = RandomForestClassifier(
                n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                max_samples=min(1.0, 300_000 / max(n_train, 1)), n_jobs=-1, random_state=seed)
        elif algo == "lgbm":
            # 작은 트리 + 강한 규제. (num_leaves=63, min_child_samples=200 설정은 실제 비율 학습에서
            #  첫 몇 번의 반복 이후 과적합으로 PR-AUC가 규칙 수준까지 무너짐 → 03 노트북 참고)
            self.m = LGBMClassifier(
                n_estimators=500, learning_rate=0.05, num_leaves=15, min_child_samples=2000, reg_lambda=10,
                subsample=0.5, subsample_freq=1, colsample_bytree=0.8, n_jobs=-1, random_state=seed, verbose=-1)
        else:
            raise ValueError(algo)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class KMeansAnomaly:
    def __init__(self, k: int = 8, max_fit_rows: int = 1_000_000, seed: int = config.SEED):
        self.k, self.max_fit_rows, self.seed = k, max_fit_rows, seed

    def fit(self, X, y):
        Xh = X[np.asarray(y) == 0]
        if len(Xh) > self.max_fit_rows:
            Xh = Xh.sample(self.max_fit_rows, random_state=self.seed)
        self.prep = make_pipeline(*_prep()).fit(Xh)
        self.km = MiniBatchKMeans(n_clusters=self.k, batch_size=8192, n_init=3, random_state=self.seed)
        self.km.fit(self.prep.transform(Xh))
        return self

    def score(self, X):
        return self.km.transform(self.prep.transform(X)).min(axis=1)


def make(algo: str, n_train: int, seed: int = config.SEED):
    return KMeansAnomaly(seed=seed) if algo == "kmeans" else Classifier(algo, n_train, seed)
