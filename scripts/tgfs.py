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
Ablations of TG-FS (same folds, same forward search):
  tgfs_fold : the max-statistic sign-flip test with the K folds as units (exact over 2^K patterns; floor p = 2^-K)
  tgfs_nomax: region-level test of the chosen candidate against its own sign-flip null (no maximum over candidates)
  tgfs_eqw  : region-level max-statistic test with equal region weights
stability_selection(): stability selection (Meinshausen & Buhlmann 2010) with the lasso, half-samples of groups,
  base columns partialled out, threshold 0.75 and q set so that the expected number of false selections is <= 1.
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
    tg = method.startswith("tgfs") and method != "tgfs_fold"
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
            if method in ("tgfs_t", "tgfs_nomax", "tgfs_eqw"):
                # weighted studentised mean of region gains, weights = records per region (matches record-level MSE)
                w = (cnt / cnt.sum()) if method != "tgfs_eqw" else np.full(R, 1.0 / R); sw2 = (w ** 2).sum()
                def Tw(M):
                    m = (w[:, None] * M).sum(0); v = (w[:, None] * (M - m) ** 2).sum(0) / (1 - sw2)
                    return np.where(v > 0, m / np.sqrt(np.clip(v, 1e-300, None) * sw2), 0.0)
                T = Tw(G)
                if method == "tgfs_nomax":   # ablation: test the chosen candidate against its own null (no max over candidates)
                    jj = int(np.argmax(T)); Tp = np.array([Tw(f[:, None] * G[:, [jj]])[0] for f in F])
                else:
                    Tp = np.array([Tw(f[:, None] * G).max() for f in F])
            else:                                                              # tgfs_sign: share of regions improved
                Sg = np.sign(G); T = (Sg > 0).mean(0)
                Tp = (((F[:, :, None] * Sg[None, :, :]) > 0).mean(1)).max(1)
            j = int(np.argmax(T))
            p = (1 + (Tp >= T[j]).sum()) / (n_perm + 1)
            accept = p < alpha; stat = dict(T=float(T[j]), p=float(p))
        elif method == "tgfs_fold":
            # ablation: same max-statistic sign-flip test, but the units are the K folds (exact, 2^K sign patterns)
            fold_gain = np.array([[Dr[fold_of == f, jj].mean() for jj in range(Dr.shape[1])] for f in range(len(folds))])
            T = _studentised(fold_gain)
            pats = np.array([[1.0 if (b >> i) & 1 == 0 else -1.0 for i in range(len(folds))] for b in range(2 ** len(folds))])
            Tp = np.array([_studentised(f[:, None] * fold_gain).max() for f in pats])
            j = int(np.argmax(T)); p = float((Tp >= T[j] - 1e-12).mean())
            accept = p < alpha; stat = dict(T=float(T[j]), p=p)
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

def stability_selection(X, y, groups, candidates, base_cols=(), B=100, pi_thr=0.75, pfer=1.0, seed=0):
    """Stability selection with the lasso (Meinshausen & Buhlmann 2010).
    Base columns are partialled out of y and of every candidate column (least squares on the training data),
    columns are standardised, and on each of B random half-samples of the groups the first q columns to enter the
    lasso path are recorded; a candidate block counts as selected when any of its columns is. Candidates selected
    in at least pi_thr of half-samples are returned. q = floor(sqrt(pfer * (2 pi_thr - 1) * p)), so the expected
    number of falsely selected columns is at most pfer under the method's exchangeability assumption."""
    from sklearn.linear_model import lasso_path
    rng = np.random.default_rng(seed)
    names = list(candidates); cols = [c for n in names for c in candidates[n]]
    owner = np.array([i for i, n in enumerate(names) for _ in candidates[n]])
    Z = X[cols].to_numpy(float); yv = np.asarray(y, float)
    if len(base_cols):
        Bm = np.column_stack([np.ones(len(yv)), X[list(base_cols)].to_numpy(float)])
        coef, *_ = np.linalg.lstsq(Bm, np.column_stack([yv, Z]), rcond=None)
        R_ = np.column_stack([yv, Z]) - Bm @ coef; yv, Z = R_[:, 0], R_[:, 1:]
    sd = Z.std(0); keep = sd > 1e-12; Z = Z[:, keep] / sd[keep]; owner = owner[keep]
    p = Z.shape[1]; q = max(1, int(np.floor(np.sqrt(pfer * (2 * pi_thr - 1) * p))))
    ug = np.unique(groups); freq = np.zeros(len(names))
    for b in range(B):
        sub = np.isin(groups, rng.choice(ug, len(ug) // 2, replace=False))
        Zs = Z[sub] - Z[sub].mean(0); ys = yv[sub] - yv[sub].mean()
        _, coefs, _ = lasso_path(Zs, ys, alphas=60, eps=1e-3)
        entry = np.array([np.argmax(np.abs(coefs[i]) > 0) if (np.abs(coefs[i]) > 0).any() else 10**9 for i in range(p)])
        first = np.argsort(entry, kind="stable")[:q]; first = first[entry[first] < 10**9]
        hit = np.zeros(len(names), bool); hit[owner[first]] = True; freq += hit
    freq /= B
    S = [names[i] for i in np.argsort(-freq) if freq[i] >= pi_thr]
    return S, [dict(q=q, p=p, pfer=pfer, pi_thr=pi_thr, freq={names[i]: round(float(freq[i]), 3) for i in range(len(names))})]

def run_method(method, X, y, groups, candidates, base_cols=(), seed=0, **kw):
    """One entry point for every rule: 'stabsel' runs stability_selection, anything else runs select()."""
    if method == "stabsel":
        return stability_selection(X, y, groups, candidates, base_cols=base_cols, seed=seed)
    return select(X, y, groups, candidates, base_cols=base_cols, method=method, seed=seed, **kw)
