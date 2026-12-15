"""Test-gated, transfer-aware forward feature selection (TG-FS) and comparison methods.

TG-FS (proposed): forward selection under group-blocked K-fold CV. At each step every remaining candidate is
added in turn; for each, the out-of-fold squared-error reduction is averaged within each held-out group (region),
giving region-level gains D[g, c]. The candidate with the largest studentised mean gain T_c (regions weighted by
their number of records, so the target is record-level MSE) is tested with a
max-statistic sign-flip randomisation test: region signs are flipped jointly across all candidates (preserving
their correlation), the maximum T over candidates is recorded for each flip, and the p-value is the share of
flips whose maximum reaches the observed T. The candidate is added if p < alpha; otherwise selection stops.
The maximum over candidates corrects for choosing the best of many at each step.

Comparison methods (all forward, same model and folds):
  score_random : random K-fold CV, add the best candidate while mean CV loss decreases (no test)
  score_blocked: group-blocked CV, add while mean CV loss decreases (as CAST ffs with default settings)
  se_blocked   : group-blocked CV, add only if fold-level loss decrease exceeds one standard error
Candidates are named blocks of columns (a categorical variable can be one block). Base columns are always in.
"""
import numpy as np, pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold, KFold

def default_model(n_jobs=1):
    return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=n_jobs, verbosity=0)

def oof_sqerr(X, y, cols, folds, make_model):
    """Out-of-fold squared errors for a model on `cols` (training-fold mean if cols is empty)."""
    e = np.empty(len(y))
    for tr, te in folds:
        if len(cols) == 0:
            p = np.full(len(te), y[tr].mean())
        else:
            p = make_model().fit(X.iloc[tr][cols], y[tr]).predict(X.iloc[te][cols])
        e[te] = (y[te] - p) ** 2
    return e

def make_folds(n, groups, blocked, k=5, seed=0):
    if blocked:
        return list(GroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.arange(n), groups=groups))
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.arange(n)))

def _studentised(M):
    # M: (n_groups, n_cand) region gains -> t statistic per candidate
    R = M.shape[0]; m = M.mean(0); s = M.std(0, ddof=1)
    return np.where(s > 0, m / (s / np.sqrt(R)), 0.0)

def select(X, y, groups, candidates, base_cols=(), method="tgfs_t", alpha=0.05, n_perm=999, k=5,
           seed=0, make_model=default_model, max_steps=None, repeats=None):
    """Return (selected candidate names, step log).
    method: tgfs_t (studentised mean region gain), tgfs_sign (share of regions improved), score_random,
    score_blocked, se_blocked. TG-FS methods average region gains over `repeats` blocked CV repetitions (default 3)."""
    rng = np.random.default_rng(seed)
    blocked = method != "score_random"
    tg = method.startswith("tgfs")
    if repeats is None: repeats = 1
    fold_sets = [make_folds(len(y), groups, blocked, k, seed + 1000 * r) for r in range(repeats)]
    folds = fold_sets[0]
    fold_of = np.empty(len(y), int)
    for i, (_, te) in enumerate(folds): fold_of[te] = i
    ug, ginv = np.unique(groups, return_inverse=True); cnt = np.bincount(ginv)
    S, log = [], []
    cols = lambda names: list(base_cols) + [c for n in names for c in candidates[n]]
    oof = lambda names: np.mean([oof_sqerr(X, y, cols(names), fs, make_model) for fs in fold_sets], axis=0)
    e_S = oof(S)
    remaining = list(candidates)
    while remaining and (max_steps is None or len(S) < max_steps):
        E = np.column_stack([oof(S + [c]) for c in remaining])
        Dr = e_S[:, None] - E                         # per-record loss reduction, (n, C)
        if tg:
            G = np.column_stack([np.bincount(ginv, weights=Dr[:, j]) / cnt for j in range(Dr.shape[1])])  # (R, C)
            R = G.shape[0]
            F = rng.choice([-1.0, 1.0], size=(n_perm, R))
            if method == "tgfs_t":
                # weighted studentised mean of region gains, weights = records per region (matches record-level MSE)
                w = cnt / cnt.sum(); sw2 = (w ** 2).sum()
                def Tw(M):
                    m = (w[:, None] * M).sum(0); v = (w[:, None] * (M - m) ** 2).sum(0) / (1 - sw2)
                    return np.where(v > 0, m / np.sqrt(np.clip(v, 1e-300, None) * sw2), 0.0)
                T = Tw(G)
                Tp = np.array([Tw(f[:, None] * G).max() for f in F])
            else:                                                              # tgfs_sign: share of regions improved
                Sg = np.sign(G); T = (Sg > 0).mean(0)
                Tp = (((F[:, :, None] * Sg[None, :, :]) > 0).mean(1)).max(1)
            j = int(np.argmax(T))
            p = (1 + (Tp >= T[j]).sum()) / (n_perm + 1)
            accept = p < alpha; stat = dict(T=float(T[j]), p=float(p))
        else:
            fold_gain = np.array([[Dr[fold_of == f, jj].mean() for jj in range(Dr.shape[1])] for f in range(len(folds))])  # (K, C)
            mg = fold_gain.mean(0); j = int(np.argmax(mg))
            if method in ("score_random", "score_blocked"):
                accept = mg[j] > 0
            elif method == "se_blocked":
                se = fold_gain[:, j].std(ddof=1) / np.sqrt(len(folds)); accept = mg[j] > se
            stat = dict(mean_gain=float(mg[j]))
        log.append(dict(step=len(S) + 1, best=remaining[j], accepted=bool(accept), **stat))
        if not accept: break
        S.append(remaining.pop(j)); e_S = E[:, j]
    return S, log

def holdout_r2(X, y, cols, tr, te, make_model=default_model):
    if len(cols) == 0: p = np.full(len(te), y[tr].mean())
    else: p = make_model().fit(X.iloc[tr][cols], y[tr]).predict(X.iloc[te][cols])
    return 1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
