"""GPU(CUDA) 모델 정의. hddfail.models 와 같은 인터페이스: fit(X, y) / score(X) (클수록 위험).

GPU로 **실제로 빨라지는 모델만** GPU로 바꾸고, 나머지는 CPU 판(hddfail.models)을 그대로 쓴다.
키는 CPU 판과 같게 두어 실험 코드를 그대로 쓸 수 있다.

키      CPU 판 (hddfail)              GPU 판 (이 파일)                                   실제 비율 학습 3,550만 행 기준
lr      sklearn LogisticRegression    PyTorch 로지스틱 회귀 (같은 목적함수, L-BFGS)      248초 → 48초,  PR-AUC 0.0300 → 0.0304
lgbm    LightGBM                      XGBoost 그래디언트 부스팅 (device="cuda")          254초 → 163초, PR-AUC 0.0488 → 0.0466
rf      sklearn RandomForest          CPU 그대로 (XGBoost GPU 랜덤 포레스트는 더 느림: 383초 vs 307초)
kmeans  sklearn MiniBatchKMeans       CPU 그대로 (GPU로 해도 6초 → 6초, 이득 없음)
rule    Backblaze 현장 규칙            같음 (학습 없음)

- pip로 받는 LightGBM은 GPU 학습이 빠진 빌드라서(-DUSE_GPU/-DUSE_CUDA 필요), 부스팅은 XGBoost로 대신한다.
  하이퍼파라미터는 LightGBM 설정에 맞췄다: 잎 15개(lossguide), 학습률 0.05, 500회, L2 10, 행 50%·열 80% 샘플링.
  LightGBM의 min_child_samples(잎당 최소 행 수)는 XGBoost에 없어서, 첫 반복의 헤시안 합 기준
  min_child_weight = 2000 × p(1-p) (p = 학습 데이터 양성 비율)로 근사했다. → lgbm 숫자는 CPU 판과 조금 다르다.
- 로지스틱 회귀는 sklearn 과 같은 문제(평균 로그손실 + L2, C=1)를 GPU에서 푸는 것이라 결과가 거의 같다
  (합성 데이터에서 점수 상관 0.999998).
- 학습된 모델은 joblib으로 저장할 수 있게 PyTorch 쪽 파라미터를 numpy로 보관하고, 계산할 때만 GPU로 올린다.
"""
from __future__ import annotations

import numpy as np
import torch
import xgboost as xgb

from hddfail import models as cpu_models
from hddfail_gpu import config

ALGOS = cpu_models.ALGOS
DEVICE = "cuda"
CHUNK = 2_000_000   # 변환·예측은 이 행 수씩 나눠 GPU 메모리 절약

if not torch.cuda.is_available():
    raise RuntimeError("hddfail_gpu 는 CUDA GPU 전용입니다. CPU에서는 hddfail 을 쓰세요.")


def _to_numpy(X) -> np.ndarray:
    if hasattr(X, "to_numpy"):
        return X.to_numpy(dtype="float32", na_value=np.nan)
    return np.asarray(X, dtype="float32")


def _gpu(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.require(a, dtype="float32", requirements="W"), device=DEVICE)


# ---------------------------------------------------------------- 전처리 (LR)
class GPUPrep:
    """부호 유지 log1p → 중앙값 대체 + 결측 표시 열 → 표준화. (hddfail.models._prep 과 같은 순서·규칙)

    - 결측 표시 열은 학습 데이터에 결측이 있던 열에만 만든다 (sklearn add_indicator 와 같음)
    - 학습 데이터에서 모두 결측인 열은 0으로 채운다 (keep_empty_features=True 와 같음)
    - 분산이 0인 열은 나누지 않는다 (StandardScaler 와 같음)
    """

    def fit(self, X):
        """열 하나씩 GPU에 올려 통계 계산 (3,500만 행도 GPU 메모리에 들어가도록)."""
        A = _to_numpy(X)
        med, has_nan, mean, std, ind_mean, ind_std = [], [], [], [], [], []
        for j in range(A.shape[1]):
            z = self._log(_gpu(np.ascontiguousarray(A[:, j])))
            nan = torch.isnan(z)
            v = z[~nan].sort().values
            k = len(v)
            m = 0.0 if k == 0 else float((v[(k - 1) // 2] + v[k // 2]) / 2)   # np.nanmedian 과 같은 중앙값
            f = torch.where(nan, torch.full_like(z, m), z)
            med.append(m)
            mean.append(float(f.mean()))
            std.append(float(f.std(unbiased=False)))
            if bool(nan.any()):
                has_nan.append(j)
                r = float(nan.float().mean())
                ind_mean.append(r)
                ind_std.append(float(np.sqrt(r * (1 - r))))
            del z, nan, v, f
        self.median_ = np.array(med, "float32")
        self.ind_cols_ = np.array(has_nan, "int64")
        self.mean_ = np.array(mean + ind_mean, "float32")
        s = np.array(std + ind_std, "float32")
        self.scale_ = np.where(s > 0, s, 1).astype("float32")
        torch.cuda.empty_cache()
        return self

    @staticmethod
    def _log(Z):
        return torch.sign(Z) * torch.log1p(torch.abs(Z))

    def transform_gpu(self, X) -> torch.Tensor:
        """CHUNK 행 이하를 넣어 GPU 텐서로 받는다."""
        Z = self._log(_gpu(_to_numpy(X)))
        nan = torch.isnan(Z)
        filled = torch.where(nan, _gpu(self.median_).expand_as(Z), Z)
        ind = nan[:, torch.as_tensor(self.ind_cols_, device=DEVICE)].float()
        return (torch.cat([filled, ind], dim=1) - _gpu(self.mean_)) / _gpu(self.scale_)


# ---------------------------------------------------------------- 로지스틱 회귀
class TorchLogistic:
    """sklearn LogisticRegression(C=1, L2, lbfgs) 과 같은 목적함수:
    평균 로그손실 + ||w||² / (2·C·n)  (절편은 규제하지 않음) 을 GPU 전체 배치 L-BFGS로 최소화."""

    def __init__(self, C: float = 1.0, max_iter: int = 500, seed: int = config.SEED):
        self.C, self.max_iter, self.seed = C, max_iter, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.prep = GPUPrep().fit(X)
        y = np.asarray(y, dtype="float32")
        n, d = len(y), len(self.prep.mean_)
        # 전처리된 행렬이 GPU 여유 메모리의 60% 안이면 GPU에 올려 두고, 아니면 고정(pinned) 메모리에 두고 매번 옮긴다
        resident = n * d * 4 < 0.6 * torch.cuda.mem_get_info()[0]
        chunks = []
        for s in range(0, n, CHUNK):
            Z, t = self.prep.transform_gpu(X.iloc[s:s + CHUNK]), _gpu(y[s:s + CHUNK])
            chunks.append((Z, t) if resident else (Z.cpu().pin_memory(), t.cpu().pin_memory()))
        p = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        w = torch.zeros(d, device=DEVICE, requires_grad=True)
        b = torch.tensor([np.log(p / (1 - p))], device=DEVICE, requires_grad=True)
        lam = 1.0 / (self.C * n)
        opt = torch.optim.LBFGS([w, b], lr=1, max_iter=self.max_iter, history_size=20,
                                tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            total = torch.zeros((), device=DEVICE)
            for Z, t in chunks:
                Z, t = Z.to(DEVICE, non_blocking=True), t.to(DEVICE, non_blocking=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, t, reduction="sum") / n
                loss.backward()
                total += loss.detach()
            reg = 0.5 * lam * (w @ w)
            reg.backward()
            return total + reg.detach()
        opt.step(closure)
        self.coef_, self.intercept_ = w.detach().cpu().numpy(), float(b.detach().cpu())
        del chunks
        torch.cuda.empty_cache()
        return self

    def score(self, X):
        w, out = _gpu(self.coef_), []
        for s in range(0, len(X), CHUNK):
            out.append(torch.sigmoid(self.prep.transform_gpu(X.iloc[s:s + CHUNK]) @ w + self.intercept_).cpu().numpy())
        return np.concatenate(out)


# ---------------------------------------------------------------- 그래디언트 부스팅 (lgbm 자리)
class XGBBoost:
    """XGBoost GPU. gain()·contrib()은 04 변수 중요도·SHAP용."""

    def __init__(self, seed: int = config.SEED):
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        p = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        self.m = xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.05, grow_policy="lossguide", max_leaves=15, max_depth=0,
            min_child_weight=2000 * p * (1 - p), reg_lambda=10, subsample=0.5, colsample_bytree=0.8,
            device=DEVICE, tree_method="hist", max_bin=256, enable_categorical=True, max_cat_to_onehot=1,
            random_state=self.seed, verbosity=0)
        self.m.fit(X, y)
        return self

    def score(self, X):
        with xgb.config_context(verbosity=0):   # CPU 데이터 → GPU 모델 예측 경고 숨김
            return self.m.predict_proba(X)[:, 1]

    def gain(self, cols) -> np.ndarray:
        g = self.m.get_booster().get_score(importance_type="total_gain")
        return np.array([g.get(c, 0.0) for c in cols])

    def contrib(self, X) -> np.ndarray:
        """TreeSHAP 기여도 (GPU). 마지막 열(기댓값)은 뺀다."""
        return self.m.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[:, :-1]


class Classifier:
    def __init__(self, algo: str, n_train: int, seed: int = config.SEED):
        self.algo = algo
        self.m = TorchLogistic(seed=seed) if algo == "lr" else XGBBoost(seed)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def score(self, X):
        return self.m.score(X)


def make(algo: str, n_train: int, seed: int = config.SEED):
    if algo in ("lr", "lgbm"):
        return Classifier(algo, n_train, seed)
    return cpu_models.make(algo, n_train, seed)   # rf·kmeans: CPU 판 그대로
