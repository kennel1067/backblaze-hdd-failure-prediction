# LightGBM 과적합 진단: 실제 비율 학습 + common + 7일 변화량, 검증 세트 반복별 PR-AUC (결과: results/tables/lgbm_diagnosis.txt)
import time, numpy as np, lightgbm as lgb
from sklearn.metrics import average_precision_score
from hddfail import dataset, features
tr, va, te = dataset.weekly("train"), dataset.weekly("valid"), dataset.weekly("test")
cols = features.columns("common", True)
Xtr, Xva, Xte = (features.matrix(d, cols) for d in (tr, va, te))
def ap_eval(y_true, y_pred): return "ap", average_precision_score(y_true, y_pred), True
variants = {
  "base(현재)": dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.5, subsample_freq=1, colsample_bytree=0.8),
  "is_unbalance": dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.5, subsample_freq=1, colsample_bytree=0.8, is_unbalance=True),
  "작은 트리": dict(n_estimators=500, learning_rate=0.05, num_leaves=15, min_child_samples=2000, subsample=0.5, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10),
}
for name, p in variants.items():
    t = time.time()
    m = lgb.LGBMClassifier(**p, n_jobs=-1, random_state=42, verbose=-1)
    m.fit(Xtr, tr.y, eval_set=[(Xva, va.y)], eval_metric=ap_eval)
    curve = m.evals_result_["valid_0"]["ap"]
    best_it = int(np.argmax(curve)) + 1
    s = m.predict_proba(Xte, num_iteration=best_it)[:, 1]
    s_full = m.predict_proba(Xte)[:, 1]
    print(f"{name}: valid AP @1/10/50/100/200/500 = {[round(curve[i-1],4) for i in (1,10,50,100,200,500)]}, best_it={best_it}, "
          f"test AP best_it={average_precision_score(te.y, s):.4f}, full={average_precision_score(te.y, s_full):.4f}, "
          f"uniq scores={len(np.unique(s_full))}, {time.time()-t:.0f}s", flush=True)
