import sys, faulthandler
faulthandler.enable(all_threads=True)      # prints the Python stack on a native crash (0xC0000005)
try:
    sys.stdout.reconfigure(line_buffering=True)  # so the last printed line is really the last one reached
except Exception:
    pass
# core libraries
import pandas as pd
import numpy as np

# visualization
import seaborn as sns
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from matplotlib.ticker import ScalarFormatter

# model selection & validation
from sklearn.model_selection import train_test_split, cross_validate, RandomizedSearchCV, TimeSeriesSplit, cross_val_score, KFold
from scipy.stats import uniform, randint

# preprocessing
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
try:
    from category_encoders import MEstimateEncoder
    import category_encoders as ce
except ImportError:
    print("category_encoders not installed -- skipped (superseded by OrderedSmoothedTargetEncoder below).")

# pipelines & column transformers
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import clone, BaseEstimator, TransformerMixin

# linear & regularized models
from sklearn.linear_model import Ridge, Lasso, ElasticNet

# ANN Model
# TensorFlow/Keras/scikeras are not used anywhere below (every ANN cell uses
# sklearn's MLPRegressor) -- guarded so this still runs on a machine without them.
try:
    import tensorflow as tf
    from keras.models import Sequential
    from keras.layers import Dense, Input
    from scikeras.wrappers import KerasRegressor
except ImportError:
    print("TensorFlow/Keras/scikeras not installed -- skipped (unused by this notebook).")
from sklearn.neural_network import MLPRegressor

# KNN Model
from sklearn.neighbors import KNeighborsRegressor

# Random Forest Model
from sklearn.ensemble import RandomForestRegressor

# boosting models
from sklearn.ensemble import GradientBoostingRegressor, VotingRegressor
from catboost import CatBoostRegressor
from catboost import Pool
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from lightgbm import early_stopping

# CMA-ES evolutionary algorithm
from cma import CMAEvolutionStrategy
from optuna.samplers import TPESampler, RandomSampler, CmaEsSampler
from joblib import Parallel, delayed
import joblib

# model evaluation matrics
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, mean_squared_error, make_scorer

# SHAP Method
import shap
from IPython.display import display
import gc, os

# Warnings
import warnings
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import nnls
from scipy import stats as scipy_stats
import math
import json
import time
from MainLib import _daily_sum_count,backward_price_index,OrderedSmoothedTargetEncoder,LeakageSafePreprocessor,hpo_make,hpo_optimize,hpo_cv_rmse,hpo_plot_convergence,hpo_decode

# ======================================================================================
# Two-level SHAP audit: faster, resumable, with progress and explicit error/uncertainty
# (inserted at module level so it can be tested on its own)
# ======================================================================================
import time, hashlib
import numpy as np
import pandas as pd
import shap
import os
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings("ignore", message=r".*sklearn\.utils\.parallel\.delayed.*", category=UserWarning)
os.environ["PYTHONWARNINGS"] = (os.environ.get("PYTHONWARNINGS", "") + ","
    "ignore:`sklearn.utils.parallel.delayed` should be used:UserWarning").strip(",")   # inherited by workers

ONLY_SHAP = False       # True = skip ALL earlier tables/figures and run only the SHAP audit (needs the saved models)
RUN_SHAP = False       # used only when ONLY_SHAP is False: True = also run the SHAP audit at the end of the full script
SHAP_PROFILE = "test"  # "small", "fast" or "paper"
SHAP_PROFILES = {
    # N: explained rows | REF_N: rows that also get a Monte-Carlo permutation reference
    # BG: background rows (same everywhere) | SEEDS: reference replicates
    # CAT_MULT: permutation budget multiplier for CatBoost | CHUNK: rows per progress step
    # REF_MULT: permutations per row for the reference (budget = REF_MULT * (2d+1) evaluations per row)
    # REF_CHUNK: rows per progress/checkpoint step in the reference (the slowest stage)
    "fast":  dict(N=1000, REF_N=300,  BG=100, SEEDS=5, CAT_MULT=4,  CHUNK=25, REF_MULT=10, REF_CHUNK=5),
    "paper": dict(N=2000, REF_N=2000, BG=100, SEEDS=5, CAT_MULT=10, CHUNK=25, REF_MULT=10, REF_CHUNK=5),
    "small": dict(N=300,  REF_N=100,  BG=50,  SEEDS=3, CAT_MULT=3,  CHUNK=25, REF_MULT=4,  REF_CHUNK=2),   # quick run, wider CIs
    "test":  dict(N=60,   REF_N=30,   BG=30,  SEEDS=3, CAT_MULT=2,  CHUNK=10, REF_MULT=10, REF_CHUNK=5),
}
SHAP_FALLBACKS = []


def _fmt_t(sec):
    if not np.isfinite(sec):
        return "?"
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


class _Progress:
    """Prints a progress line with elapsed time and ETA at most every `every` seconds."""
    def __init__(self, total, desc, every=10.0):
        self.total, self.desc, self.every = max(int(total), 1), desc, every
        self.done, self.t0 = 0, time.time()
        self.last = self.t0

    def update(self, k=1):
        self.done += k
        now = time.time()
        if now - self.last >= self.every or self.done >= self.total:
            self.last = now
            el = now - self.t0
            eta = el / self.done * (self.total - self.done)
            print(f"    [{self.desc}] {self.done}/{self.total} ({100 * self.done / self.total:.0f}%) "
                  f"elapsed {_fmt_t(el)}, ETA {_fmt_t(eta)}", flush=True)


def _perm_values(f, bg, X, max_evals, seed, desc, chunk, ckpt=None):
    """Model-agnostic permutation SHAP, run in row chunks so progress can be shown.
    Works for multi-output f (returns (n, d, k)). If `ckpt` is given, finished rows are saved
    after every chunk and reused when the script is restarted."""
    masker = shap.maskers.Independent(bg, max_samples=len(bg))
    ex = shap.PermutationExplainer(f, masker, seed=seed)
    prog, out, done = _Progress(len(X), desc), [], 0
    if ckpt and os.path.exists(ckpt):
        prev = np.load(ckpt)
        if len(prev) <= len(X):
            out, done = [prev], len(prev)
            prog.done = done
            print(f"    [{desc}] resuming from checkpoint: {done}/{len(X)} rows already done", flush=True)
    for i in range(done, len(X), chunk):
        part = X[i:i + chunk]
        out.append(np.asarray(ex(part, max_evals=max_evals, silent=True).values))
        prog.update(len(part))
        if ckpt:
            np.save(ckpt, np.concatenate(out, axis=0))
    return np.concatenate(out, axis=0)


def _benchmark_reference(composite, base_est, model_order, bg, Xr, max_evals, cfg):
    """Time ONE explained row's worth of work and print a per-model breakdown and a total estimate,
    so a multi-hour run is visible before it starts."""
    n_rows_per_explained = max_evals * len(bg)
    batch = np.repeat(Xr[:1], n_rows_per_explained, axis=0)
    print(f"\n[benchmark] one explained row = {n_rows_per_explained:,} masked evaluations "
          f"({max_evals:,} x {len(bg)} background rows)", flush=True)
    tot = 0.0
    for k, e in zip(model_order, base_est):
        t = time.time(); e.predict(batch); dt = time.time() - t
        tot += dt
        print(f"[benchmark]   {k:6s} {dt:8.1f} s per explained row", flush=True)
    est = tot * len(Xr) * cfg["SEEDS"]
    print(f"[benchmark] estimated reference time: ~{_fmt_t(est)} "
          f"({len(Xr)} rows x {cfg['SEEDS']} seeds; the slowest model dominates)", flush=True)
    if est > 3600:
        print("[benchmark] WARNING: this is more than an hour. Lower REF_N, REF_MULT, BG or SEEDS in the "
              "profile (or exclude nothing: all base models are needed for an exact composite).", flush=True)
    return est


def _tree_worker(est, Xs_, bg_, mode, chunk):
    import numpy as _np, shap as _shap
    ex = _shap.TreeExplainer(est, data=(bg_ if mode == "interventional" else None),
                             feature_perturbation=mode)
    out = _np.vstack([
        _np.asarray(ex.shap_values(_np.ascontiguousarray(Xs_[i:i + chunk]), check_additivity=False))
        for i in range(0, len(Xs_), chunk)
    ])
    # guard: attributions + base value must reproduce the model's predictions
    k = min(len(Xs_), 200)
    gap = float(_np.abs(out[:k].sum(1) + _np.ravel(ex.expected_value)[0] - est.predict(Xs_[:k])).max())
    if gap > 1e-2:
        raise ValueError(f"SHAP additivity violated (max gap {gap:.3g}); values unreliable")
    return out


def _phi_one_model(est, name, Xs, bg, cfg, desc):
    d = Xs.shape[1]
    if name == "cat":
        # Depthwise CatBoost with min_data_in_leaf > 1: tree-SHAP is not additive -> use the
        # model-agnostic permutation explainer (additive by construction).
        SHAP_FALLBACKS.append(name)
        return _perm_values(est.predict, bg, Xs, cfg["CAT_MULT"] * (2 * d + 1), 0, desc, cfg["CHUNK"])
    if name in {"xgb", "lgb", "gbr", "rf"}:
        last = None
        for mode in ("interventional", "tree_path_dependent"):
            try:
                # separate process: a native SHAP crash kills only the worker, not the script
                out = Parallel(n_jobs=2)(
                    delayed(_tree_worker)(est, Xs, bg, mode, 50 if name == "rf" else 100) for _ in range(1))[0]
                if mode != "interventional":
                    SHAP_FALLBACKS.append(name)
                    print(f"WARNING: '{name}' used tree_path_dependent SHAP (report this in the paper).", flush=True)
                return out
            except Exception as e:
                last = e
                print(f"    SHAP {mode} failed for '{name}': {type(e).__name__}", flush=True)
        if hasattr(est, "get_booster"):
            import xgboost as _xgb
            SHAP_FALLBACKS.append(name)
            print(f"WARNING: '{name}' used XGBoost native pred_contribs (report this in the paper).", flush=True)
            return est.get_booster().predict(_xgb.DMatrix(Xs), pred_contribs=True)[:, :-1]
        raise last
    if name in {"ridge", "lasso", "enet"}:
        return shap.LinearExplainer(est, shap.maskers.Independent(bg)).shap_values(Xs)
    return _perm_values(est.predict, bg, Xs, 2 * d + 1, 0, desc, cfg["CHUNK"])   # knn, ann


def _transform_rows(prep, X, idx, label):
    """Transform ONLY the rows in `idx` (not the whole, possibly huge, dataset).
    Safety check: the result for a row must not depend on which other rows are in the batch;
    if it does (e.g. an order-dependent target encoder), fall back to transforming everything."""
    take = (lambda rows: X.iloc[rows]) if hasattr(X, "iloc") else (lambda rows: X[rows])
    out = np.asarray(prep.transform(take(idx)))
    k = min(40, max(1, len(idx) // 2))   # probe batch must differ from the full batch
    probe = np.asarray(prep.transform(take(idx[:k])))
    try:
        same = probe.shape == out[:k].shape and np.allclose(probe.astype(float), out[:k].astype(float),
                                                            equal_nan=True, rtol=1e-6, atol=1e-9)
    except Exception:
        same = False
    if not same:
        print(f"    note: preprocessor output for {label} depends on the batch; transforming all rows "
              f"(slower, but identical to the old behaviour)", flush=True)
        out = np.asarray(prep.transform(X))[idx]
    return out


def _topk(M, k):
    return np.argsort(-np.abs(M), axis=1)[:, :k]


def _kind_metrics(A, R, grp_cols, rng, boot=500):
    """Compare an approximate attribution A (m,d) with the permutation reference R (S,m,d)."""
    from scipy import stats as sps
    ref = R.mean(0)
    den = np.abs(ref).sum(1).clip(1e-12)
    eps = np.abs(A - ref).sum(1) / den                      # per-instance relative L1 error
    mc = (np.abs(R - ref).sum(2) / den).mean(0)             # per-instance Monte-Carlo noise of the reference
    m = len(A)
    idxs = [rng.integers(0, m, m) for _ in range(boot)]
    ga, gr = np.abs(A).mean(0), np.abs(ref).mean(0)
    rho_b = [sps.spearmanr(np.abs(A[i]).mean(0), np.abs(ref[i]).mean(0)).statistic for i in idxs]
    top5 = lambda v: set(np.argsort(-v)[:5])
    t1 = _topk(A, 1)[:, 0] == _topk(ref, 1)[:, 0]
    t3 = np.mean([len(set(a) & set(b)) for a, b in zip(_topk(A, 3), _topk(ref, 3))]) / 3
    GA = np.column_stack([A[:, c].sum(1) for c in grp_cols])
    GR = np.column_stack([ref[:, c].sum(1) for c in grp_cols])
    g1 = np.abs(GA).argmax(1) == np.abs(GR).argmax(1)
    j = np.abs(ref).argmax(1)
    sign_top = np.sign(A[np.arange(m), j]) == np.sign(ref[np.arange(m), j])
    q = lambda v, p: float(np.quantile(v, p))
    t11 = {
        "Median eps (%)": 100 * np.median(eps),
        "P90 eps (%)": 100 * q(eps, 0.9),
        "Spearman rho": sps.spearmanr(ga, gr).statistic,
        "rho CI95": np.quantile(rho_b, [0.025, 0.975]).tolist(),
        "Top-5 overlap": len(top5(ga) & top5(gr)),
        "Sign agreement (%)": 100 * (np.sign(A) == np.sign(ref)).mean(),
        "MC error of reference, median (%)": 100 * np.median(mc),
    }
    meds = [np.median(eps[i]) for i in idxs]
    p90s = [q(eps[i], 0.9) for i in idxs]
    t11b = {
        "Instances audited": m,
        "Relative L1 error eps: median (%)": 100 * np.median(eps),
        "  median, 95% bootstrap CI (%)": [100 * q(meds, 0.025), 100 * q(meds, 0.975)],
        "Relative L1 error eps: P90 (%)": 100 * q(eps, 0.9),
        "  P90, 95% bootstrap CI (%)": [100 * q(p90s, 0.025), 100 * q(p90s, 0.975)],
        "Relative L1 error eps: P95 (%)": 100 * q(eps, 0.95),
        "Relative L1 error eps: P99 (%)": 100 * q(eps, 0.99),
        "Relative L1 error eps: max (%)": 100 * eps.max(),
        "Reference MC noise floor: median (%)": 100 * np.median(mc),
        "Reference MC noise floor: P90 (%)": 100 * q(mc, 0.9),
        "Instances with eps <= 2x own MC noise (%)": 100 * np.mean(eps <= 2 * mc),
        "Top-1 feature agrees with reference (%)": 100 * t1.mean(),
        "Top-3 feature overlap with reference (mean share)": t3,
        "Top-1 feature group agrees (%)": 100 * g1.mean(),
        "Sign of the dominant feature agrees (%)": 100 * sign_top.mean(),
    }
    return t11, t11b, dict(eps=eps, mc=mc, top1=t1, grp1=g1)


def shap_two_level_audit(fitted_models, model_order, nnls_w, meta_model, prep, X_valid, X_train,
                         feature_groups, profile="fast", cache_dir="shap_cache", seed=0):
    """Two-level SHAP (base-model SHAP combined through the stacker) with
    (i) a resumable cache, (ii) progress/ETA, (iii) error and uncertainty reporting."""
    cfg = SHAP_PROFILES[profile]
    t_all = time.time()
    print(f"\n=== Two-level SHAP audit, profile '{profile}': {cfg} ===", flush=True)
    rng = np.random.default_rng(seed)

    n, nbg = min(len(X_valid), cfg["N"]), min(len(X_train), cfg["BG"])
    xs_idx = rng.choice(len(X_valid), n, replace=False)
    bg_idx = rng.choice(len(X_train), nbg, replace=False)
    print(f"sampling {n:,} of {len(X_valid):,} validation rows and {nbg:,} of {len(X_train):,} training rows "
          f"(only these are transformed)", flush=True)
    # contiguous float64: SHAP's C extension can hard-crash on object/float32/non-contiguous input
    Xs = np.ascontiguousarray(_transform_rows(prep, X_valid, xs_idx, "validation rows"), dtype=np.float64)
    bg = np.ascontiguousarray(_transform_rows(prep, X_train, bg_idx, "background rows"), dtype=np.float64)
    fn = list(prep.get_feature_names_out())
    d, M = Xs.shape[1], len(model_order)
    base_est = [fitted_models[k].named_steps[list(fitted_models[k].named_steps)[-1]] for k in model_order]
    nnls_w = np.asarray(nnls_w, dtype=np.float64)

    # --- cache signature: changes whenever the settings, the rows or any fitted model change -----
    h = hashlib.sha1()
    h.update(repr((profile, sorted(cfg.items()), n, nbg, d, seed, list(model_order))).encode())
    h.update(nnls_w.tobytes())
    h.update(Xs[:64].tobytes())
    P64 = np.column_stack([e.predict(Xs[:64]) for e in base_est])
    h.update(np.round(P64, 6).tobytes())
    h.update(np.round(meta_model.predict(P64), 6).tobytes())
    cdir = os.path.join(cache_dir, h.hexdigest()[:10])
    os.makedirs(cdir, exist_ok=True)
    print(f"cache folder: {cdir}  (partial results are reused if you restart)", flush=True)

    # --- level 1: SHAP of every base model --------------------------------------------------------
    Phi = []
    for j, (name, est) in enumerate(zip(model_order, base_est), 1):
        path = os.path.join(cdir, f"phi_{name}.npy")
        if os.path.exists(path):
            Phi.append(np.load(path))
            print(f"[level 1: {j}/{M}] {name}: loaded from cache", flush=True)
            continue
        t = time.time()
        print(f"[level 1: {j}/{M}] {name} ({type(est).__name__}) ...", flush=True)
        phi = np.asarray(_phi_one_model(est, name, Xs, bg, cfg, desc=name))
        np.save(path, phi)
        Phi.append(phi)
        print(f"[level 1: {j}/{M}] {name} done in {_fmt_t(time.time() - t)}", flush=True)
    Phi = np.stack(Phi)                                              # (M, n, d)

    # --- level 2: SHAP of the stacker over the base-model outputs --------------------------------
    Ps = np.column_stack([e.predict(Xs) for e in base_est])
    Pbg = np.column_stack([e.predict(bg) for e in base_est])
    phi_nnls = np.tensordot(nnls_w, Phi, axes=1)                     # exact by linearity
    path = os.path.join(cdir, "psi.npy")
    if os.path.exists(path):
        psi = np.load(path)
    else:
        print("[level 2] SHAP of the Random Forest stacker ...", flush=True)
        psi = np.asarray(_phi_one_model(meta_model, "rf", np.ascontiguousarray(Ps), np.ascontiguousarray(Pbg),
                                        cfg, desc="stacker"))
        np.save(path, psi)
    tot = Phi.sum(2)                                                 # (M, n)
    safe = np.where(np.abs(tot) < 1e-9, 1e-9, tot)
    phi_rf = np.einsum("nm,mnd->nd", psi, Phi / safe[..., None])     # proportional allocation

    # --- efficiency check on ALL explained rows: do the attributions add up to the prediction? ---
    f_nnls, f_rf = Ps @ nnls_w, meta_model.predict(Ps)
    base_nnls, base_rf = float((Pbg @ nnls_w).mean()), float(meta_model.predict(Pbg).mean())
    eff_nnls = np.abs(phi_nnls.sum(1) - (f_nnls - base_nnls))
    eff_rf = np.abs(phi_rf.sum(1) - (f_rf - base_rf))

    # --- reference: permutation SHAP of the composite model, NNLS and RF in ONE pass -------------
    ref_idx = np.arange(n) if cfg["REF_N"] >= n else np.sort(rng.choice(n, cfg["REF_N"], replace=False))
    Xr = Xs[ref_idx]

    def composite(Xm):
        P = np.column_stack([e.predict(Xm) for e in base_est])
        return np.column_stack([P @ nnls_w, meta_model.predict(P)])  # two outputs share all base predictions

    max_evals = cfg.get("REF_MULT", 10) * (2 * d + 1)
    refs = []
    if not all(os.path.exists(os.path.join(cdir, f"ref_seed{s}.npy")) for s in range(cfg["SEEDS"])):
        _benchmark_reference(composite, base_est, model_order, bg, Xr, max_evals, cfg)
    for s in range(cfg["SEEDS"]):
        path = os.path.join(cdir, f"ref_seed{s}.npy")
        if os.path.exists(path):
            refs.append(np.load(path))
            print(f"[reference {s + 1}/{cfg['SEEDS']}] loaded from cache", flush=True)
            continue
        t = time.time()
        print(f"[reference {s + 1}/{cfg['SEEDS']}] permutation SHAP of the composite on {len(Xr)} rows ...", flush=True)
        vals = _perm_values(composite, bg, Xr, max_evals, s, f"reference seed {s + 1}",
                            cfg.get("REF_CHUNK", 5), ckpt=os.path.join(cdir, f"ref_seed{s}_partial.npy"))
        np.save(path, vals)
        refs.append(vals)
        print(f"[reference {s + 1}/{cfg['SEEDS']}] done in {_fmt_t(time.time() - t)}", flush=True)
    R = {"nnls": np.stack([r[..., 0] for r in refs]), "rf": np.stack([r[..., 1] for r in refs])}

    # --- metrics -----------------------------------------------------------------------------------
    idx_fn = {f: i for i, f in enumerate(fn)}
    grp_cols = [[idx_fn[f] for f in fs if f in idx_fn] for fs in feature_groups.values()]
    res = {}
    for kind, A in [("nnls", phi_nnls[ref_idx]), ("rf", phi_rf[ref_idx])]:
        res[kind] = _kind_metrics(A, R[kind], grp_cols, rng)
    names = {"nnls": "NNLS stacker", "rf": "Random Forest stacker"}
    table11 = pd.DataFrame({names[k]: res[k][0] for k in res})
    table11b = pd.DataFrame({names[k]: res[k][1] for k in res})
    eff = {"nnls": eff_nnls, "rf": eff_rf}
    extra = {
        "Efficiency: max |sum(phi) - (f(x) - base)| (all rows)": {names[k]: float(eff[k].max()) for k in eff},
        "Efficiency: share of rows with gap > 1e-3 (%)": {names[k]: 100 * float((eff[k] > 1e-3).mean()) for k in eff},
        "Rows used for the efficiency check": {names[k]: n for k in eff},
    }
    for lab, vals in extra.items():
        table11b.loc[lab] = [vals[names["nnls"]], vals[names["rf"]]]
    table11b.loc["Base-model totals near zero, |sum| < 1e-3 (% of pairs)"] = [
        np.nan, 100 * float((np.abs(tot) < 1e-3).mean())]

    per_inst = pd.DataFrame({
        "valid_row": xs_idx[ref_idx],
        "eps_nnls": res["nnls"][2]["eps"], "mc_noise_nnls": res["nnls"][2]["mc"],
        "eps_rf": res["rf"][2]["eps"], "mc_noise_rf": res["rf"][2]["mc"],
        "top1_feature_match_nnls": res["nnls"][2]["top1"], "top1_feature_match_rf": res["rf"][2]["top1"],
        "top1_group_match_rf": res["rf"][2]["grp1"],
    })
    per_inst["rf_error_exceeds_2x_mc_noise"] = per_inst["eps_rf"] > 2 * per_inst["mc_noise_rf"]

    # --- grouped attribution shares with bootstrap CI (all explained rows) ------------------------
    group_rows = []
    for gi, g in enumerate(feature_groups):
        row = {"Group": g}
        for lab, A in [("NNLS", phi_nnls), ("RF", phi_rf)]:
            def share(ii, A=A, gi=gi):
                num = np.abs(A[ii][:, grp_cols[gi]].sum(1)).sum()
                den = sum(np.abs(A[ii][:, c].sum(1)).sum() for c in grp_cols)
                return 100 * num / den
            bs = [share(rng.integers(0, n, n)) for _ in range(500)]
            row[lab] = share(np.arange(n))
            row[lab + " CI95"] = np.quantile(bs, [0.025, 0.975]).tolist()
        group_rows.append(row)
    table12 = pd.DataFrame(group_rows)

    print(f"\n=== SHAP audit finished in {_fmt_t(time.time() - t_all)} ===", flush=True)
    return dict(table11=table11, table11b=table11b, table12=table12, per_instance=per_inst,
                phi_nnls=phi_nnls, phi_rf=phi_rf, ref_idx=ref_idx, xs_idx=xs_idx)


try:
    display
except NameError:          # running outside a notebook-style environment
    display = print


def run_shap_section(fitted_models, model_order, nnls_w, meta_model, X_valid, X_train,
                     categorical_cols, numerical_cols, profile):
    """Define the feature groups, run the two-level SHAP audit, write Tables 11/11b/12 and display them."""
    if nnls_w is None:
        raise ValueError("nnls_w is missing (stacking_meta.pkl has no 'nnls_w'); rerun the stacking step once.")
    FEATURE_GROUPS = {
        "Identity": [c for c in ["building_name_en", "project_name_en", "master_project_en", "area_name_en"] if c in categorical_cols],
        "Size": [c for c in ["procedure_area", "rooms_en"] if c in categorical_cols + numerical_cols],
        "Local price level": [c for c in ["area_price_index", "project_premium"] if c in numerical_cols],
        "Time": [c for c in ["year", "quarter", "month", "days_since_start"] if c in numerical_cols],
        "Activity": [c for c in ["building_freq"] if c in numerical_cols],
        "Accessibility": [c for c in ["nearest_metro_en", "nearest_landmark_en", "nearest_mall_en"] if c in categorical_cols],
        "Property and procedure": [c for c in ["property_type_en", "property_sub_type_en", "reg_type_en", "procedure_name_en", "has_parking"] if c in categorical_cols + numerical_cols],
    }


    audit = shap_two_level_audit(
        fitted_models, model_order, nnls_w, meta_model,
        fitted_models[model_order[0]].named_steps["preprocessor"],
        X_valid, X_train, FEATURE_GROUPS, profile=profile)
    audit["table11"].to_csv("Table11_shap_fidelity.csv")
    audit["table11b"].to_csv("Table11b_audit_trail_error.csv")
    audit["table12"].to_csv("Table12_grouped_attribution.csv", index=False)
    audit["per_instance"].to_csv("audit_trail_per_instance.csv", index=False)
    if SHAP_FALLBACKS:
        print("SHAP methods that differ from interventional tree-SHAP (state in the paper):", sorted(set(SHAP_FALLBACKS)))
    display(audit["table11"])
    display(audit["table11b"])
    display(audit["table12"])
    return audit


if __name__ == "__main__":




    from pathlib import Path

    _candidates = [
        Path("Transactions.csv"),
    ]
    _data_path = next((p for p in _candidates if p.exists()), Path("Transactions.csv"))
    print("Loading:", _data_path.resolve())
    data = pd.read_csv(_data_path)

    print(f"Duplicates found: {data.duplicated().sum()}")
    data = data.drop_duplicates()
    data = data[
        (data["property_usage_en"] == "Residential") &
        (data["property_type_en"] != "Land")
        ]

    data['instance_date'] = pd.to_datetime(
        data['instance_date'],
        format='%d-%m-%Y',
        errors='coerce'
    )

    data = data.sort_values("instance_date")
    data = data.dropna(subset=['instance_date'])

    valid_types = [
        'Sell',
        'Sell - Pre registration',
        'Delayed Sell',
        'Sell Development',
        'Sell Development - Pre Registration'
    ]

    data = data[data['procedure_name_en'].isin(valid_types)]
    data = data.drop(columns=['transaction_id', 'trans_group_id', 'procedure_id', 'property_type_id', 'property_sub_type_id', 'reg_type_id', 'area_id', 'project_number' , 'no_of_parties_role_1', 'no_of_parties_role_2', 'no_of_parties_role_3'])

    # Drop leakage-prone features to improve model generalization
    data = data.drop(columns=['meter_rent_price', 'rent_value'])

    # Drop repetitive features with the same values but different language
    data = data.drop(columns=['trans_group_ar', 'procedure_name_ar', 'property_usage_ar', 'property_type_ar', 'property_sub_type_ar', 'reg_type_ar', 'area_name_ar', 'building_name_ar', 'project_name_ar', 'master_project_ar', 'nearest_landmark_ar', 'nearest_metro_ar', 'nearest_mall_ar', 'rooms_ar'])
    #%%
    # Drop columns that have only one unique value
    cols_one_value = data.nunique()[data.nunique() == 1].index
    print(cols_one_value.tolist())
    data.drop(columns=data.nunique()[data.nunique() == 1].index, inplace=True)
    data["year"] = data["instance_date"].dt.year
    data["month"] = data["instance_date"].dt.month
    data["quarter"] = data["instance_date"].dt.quarter
    data = data.sort_values("instance_date").reset_index(drop=True)
    data["days_since_start"] = (data["instance_date"] - data["instance_date"].min()).dt.days
    data["_day"] = data["instance_date"].dt.normalize()

    WINDOW_DAYS = 365
    MIN_COUNT = 20

    if "meter_sale_price" in data.columns:
        ppsm = data["meter_sale_price"].astype(float)
    else:
        ppsm = data["actual_worth"].astype(float) / data["procedure_area"].clip(lower=1).astype(float)

    data["area_price_index"] = backward_price_index(data, "area_name_en", ppsm.to_numpy())
    prem = backward_price_index(data, "master_project_en", ppsm.to_numpy())
    data["project_premium"] = np.where(np.isnan(prem), data["area_price_index"], prem)

    bd = _daily_sum_count(data, "building_name_en", ppsm.to_numpy())
    bd["_bf"] = bd.groupby("building_name_en")["count"].cumsum() - bd["count"]
    data["building_freq"] = data[["building_name_en", "_day"]].merge(
        bd[["building_name_en", "_day", "_bf"]],
        on=["building_name_en", "_day"],
        how="left",
    )["_bf"].to_numpy()

    data = data.drop(columns=['meter_sale_price'])

    y = data["actual_worth"]
    X = data.drop(columns=["actual_worth"])

    TRAIN_END = pd.Timestamp("2023-06-30")
    CAL_END = pd.Timestamp("2023-12-31")

    dates = pd.to_datetime(X["instance_date"])
    train_mask = dates <= TRAIN_END
    cal_mask = (dates > TRAIN_END) & (dates <= CAL_END)
    test_mask = dates > CAL_END

    print("Date range:", dates.min(), "→", dates.max())
    print(
        f"Chronological windows | train={int(train_mask.sum()):,} "
        f"cal={int(cal_mask.sum()):,} test={int(test_mask.sum()):,}"
    )
    if int(train_mask.sum()) == 0 or int(test_mask.sum()) == 0:
        raise ValueError(
            "Chronological windows are empty. Check instance_date parsing and TRAIN_END/CAL_END."
        )

    new_bld = set(X.loc[test_mask, "building_name_en"].astype(str)) - set(
        X.loc[train_mask, "building_name_en"].astype(str)
    )
    print(f"Buildings that appear in test but not in train: {len(new_bld):,}")

    X_train, y_train = X.loc[train_mask].copy(), y.loc[train_mask].copy()
    X_cal, y_cal = X.loc[cal_mask].copy(), y.loc[cal_mask].copy()
    X_test, y_test = X.loc[test_mask].copy(), y.loc[test_mask].copy()

    # Alias used by the original later cells: held-out evaluation = chronological test.
    X_valid, y_valid = X_test, y_test

    # Secondary interpolation benchmark (revised manuscript, random-split section).
    X_rand_train, X_rand_valid, y_rand_train, y_rand_valid = train_test_split(
        X, y, train_size=0.8, test_size=0.2, random_state=42
    )

    clip_lo, clip_hi = np.quantile(y_train, [0.001, 0.999])
    y_train_clipped = np.clip(y_train, clip_lo, clip_hi)
    print(f"Train-only clip thresholds (AED): {clip_lo:.2f} – {clip_hi:.2f}")

    y_train_log = np.log1p(y_train_clipped)
    y_cal_log = np.log1p(y_cal)
    y_valid_log = np.log1p(y_valid)
    y_test_log = y_valid_log

    rand_lo, rand_hi = np.quantile(y_rand_train, [0.001, 0.999])
    y_rand_train_log = np.log1p(np.clip(y_rand_train, rand_lo, rand_hi))
    y_rand_valid_log = np.log1p(y_rand_valid)

    DATE_COLS = [c for c in ["instance_date", "_day"] if c in X_train.columns]

    categorical_cols = [
        cname for cname in X_train.columns
        if X_train[cname].dtype == "object" and cname not in DATE_COLS
    ]
    numerical_cols = [
        cname for cname in X_train.columns
        if X_train[cname].dtype in ["int64", "float64", "int32", "int16", "float32"]
           and cname not in DATE_COLS
    ]
    my_cols = categorical_cols + numerical_cols + DATE_COLS

    def _align(_X):
        return _X[my_cols].copy()

    X_train = _align(X_train)
    X_valid = _align(X_valid)
    X_cal = _align(X_cal)
    X_test = _align(X_test)
    X_rand_train = _align(X_rand_train)
    X_rand_valid = _align(X_rand_valid)



    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("targetEn", OrderedSmoothedTargetEncoder(cols=categorical_cols, date_col="_day", smoothing=20.0)),
    ])

    # SimpleImputer + OrderedSmoothedTargetEncoder: the encoder expects a DataFrame with a date
    # column, which ColumnTransformer will not pass. Encode categoricals in a wrapper instead.

    preprocessor = LeakageSafePreprocessor(
        cat_cols=categorical_cols,
        num_cols=numerical_cols,
        date_cols=DATE_COLS,
        smoothing=20.0,
    )

    if ONLY_SHAP:
        # Jump straight to SHAP: reuse the models and stacker saved by the earlier full run.
        print("ONLY_SHAP = True: skipping all tables and figures; running the SHAP audit only.", flush=True)
        _need = ["meta_model.pkl", "stacking_meta.pkl", "feature_order.npy"]
        _missing = [f for f in _need if not os.path.exists(f)]
        if _missing:
            raise FileNotFoundError(f"ONLY_SHAP needs files from a completed full run: missing {_missing}")
        meta_model = joblib.load("meta_model.pkl")
        nnls_w = joblib.load("stacking_meta.pkl").get("nnls_w", None)
        model_order = list(np.load("feature_order.npy"))
        _missing = [f"fitted_tscv_{k}.pkl" for k in model_order if not os.path.exists(f"fitted_tscv_{k}.pkl")]
        if _missing:
            raise FileNotFoundError(f"ONLY_SHAP needs the fitted models from a completed full run: missing {_missing}")
        fitted_models = {k: joblib.load(f"fitted_tscv_{k}.pkl") for k in model_order}

        yn_tr = np.asarray(y_train_log, dtype=float)
        yn_va = np.asarray(y_valid_log, dtype=float)
        rng = np.random.default_rng(0)

        sub = np.sort(rng.choice(len(yn_tr), 500, replace=False))
        Xtr = X_train.iloc[sub]

        sub1 = np.sort(rng.choice(len(yn_va), 200, replace=False))
        Xva = X_valid.iloc[sub1]

        run_shap_section(fitted_models, model_order, nnls_w, meta_model, Xva, Xtr,
                         categorical_cols, numerical_cols, SHAP_PROFILE)
        raise SystemExit(0)

    def mape_original_scale(y_true_log, y_pred_log):
        y_pred_log_c = np.clip(y_pred_log, a_min=-10, a_max=y_train_log.max() + 2)
        return mean_absolute_percentage_error(np.expm1(y_true_log), np.expm1(y_pred_log_c))

    mape_orig_scorer = make_scorer(mape_original_scale, greater_is_better=False)

    #Table4
    # HPO_SUBSAMPLE = 500
    # HPO_SEEDS = [0, 1,2]
    # HPO_LEARNERS = [
    #     "XGBoost", "LightGBM", "CatBoost", "GBR", "Random Forest", "KNN", "ANN",
    #     "Ridge", "Lasso", "ElasticNet",
    # ]
    #
    # # Search spaces -- copied verbatim from revision_analyses.py's SPACES dict
    # # (NOT the shorter boxes used by the original per-model CMA-ES cells above).
    # HPO_SPACES = {
    #     "XGBoost": [("learning_rate", "float", 0.003, 0.2, True), ("max_depth", "int", 3, 12, False),
    #                 ("n_estimators", "int", 300, 3000, False), ("subsample", "float", 0.5, 1.0, False),
    #                 ("colsample_bytree", "float", 0.4, 1.0, False), ("min_child_weight", "float", 1, 20, False),
    #                 ("gamma", "float", 0, 5, False), ("reg_alpha", "float", 1e-6, 1, True),
    #                 ("reg_lambda", "float", 1e-3, 100, True)],
    #     "LightGBM": [("learning_rate", "float", 1e-3, 0.2, True), ("max_depth", "int", 3, 15, False),
    #                  ("n_estimators", "int", 500, 3000, False), ("subsample", "float", 0.6, 1.0, False),
    #                  ("colsample_bytree", "float", 0.4, 1.0, False), ("min_child_samples", "int", 5, 100, False),
    #                  ("min_split_gain", "float", 0, 5, False), ("reg_alpha", "float", 1e-5, 1, True),
    #                  ("reg_lambda", "float", 1e-3, 100, True), ("num_leaves", "int", 2, 512, False)],
    #     "CatBoost": [("learning_rate", "float", 1e-3, 0.3, True), ("depth", "int", 4, 14, False),
    #                  ("iterations", "int", 500, 3000, False), ("l2_leaf_reg", "float", 1, 50, False),
    #                  ("random_strength", "float", 0, 2, False), ("bagging_temperature", "float", 0, 2, False),
    #                  ("colsample_bylevel", "float", 0.5, 1.0, False), ("min_data_in_leaf", "int", 1, 100, False)],
    #     "GBR": [("learning_rate", "float", 0.005, 0.1, True), ("max_depth", "int", 2, 8, False),
    #             ("n_estimators", "int", 300, 2000, False), ("subsample", "float", 0.5, 1.0, False),
    #             ("min_samples_split", "int", 2, 50, False), ("min_samples_leaf", "int", 1, 30, False),
    #             ("max_features", "float", 0.4, 1.0, False)],
    #     "Random Forest": [("n_estimators", "int", 200, 1500, False), ("max_depth", "int", 4, 30, False),
    #                       ("max_features", "float", 0.2, 1.0, False), ("min_samples_split", "int", 2, 50, False),
    #                       ("min_samples_leaf", "int", 1, 30, False), ("bootstrap", "cat", [True, False], None, False),
    #                       ("max_samples", "float", 0.4, 1.0, False)],
    #     "KNN": [("n_neighbors", "int", 5, 2000, True), ("weights", "cat", ["uniform", "distance"], None, False),
    #             ("algorithm", "cat", ["brute", "auto"], None, False), ("leaf_size", "int", 20, 200, True),
    #             ("p", "cat", [1, 2], None, False)],
    #     "ANN": [("units", "int", 32, 256, True), ("layers", "int", 1, 4, False),
    #             ("activation", "cat", ["relu", "tanh"], None, False), ("alpha", "float", 1e-4, 1e-1, True),
    #             ("learning_rate_init", "float", 1e-5, 5e-3, True), ("batch_size", "int", 32, 512, True),
    #             ("solver", "cat", ["adam", "sgd"], None, False)],
    #     "Ridge": [("alpha", "float", 1e-4, 100, True)],
    #     "Lasso": [("alpha", "float", 1e-4, 100, True)],
    #     "ElasticNet": [("alpha", "float", 1e-4, 100, True), ("l1_ratio", "float", 0.01, 0.99, False)],
    # }
    # HPO_BUDGET = {"XGBoost": (15, 20), "LightGBM": (15, 20), "CatBoost": (10, 15), "GBR": (10, 15),
    #               "Random Forest": (10, 15), "KNN": (10, 15), "ANN": (12, 15),
    #               "Ridge": (8, 10), "Lasso": (8, 10), "ElasticNet": (8, 10)}
    # HPO_FOLDS = {k: (5 if k in ("Ridge", "Lasso", "ElasticNet") else 3) for k in HPO_SPACES}
    # # Capacity-matched default: same as revision_analyses.py's CAPACITY dict.
    # HPO_CAPACITY = {"XGBoost": "n_estimators", "LightGBM": "n_estimators", "CatBoost": "iterations",
    #                 "GBR": "n_estimators", "Random Forest": "n_estimators"}
    #
    #
    #
    #
    #
    # HPO_TABLE4_CACHE = "Table4_hpo_comparison.csv"
    # HPO_PARAMS_CACHE = "TableS8_cmaes_params.json"
    # if os.path.exists(HPO_TABLE4_CACHE) and os.path.exists(HPO_PARAMS_CACHE):
    #     t4 = pd.read_csv(HPO_TABLE4_CACHE)
    #     print("loaded", HPO_TABLE4_CACHE, "and", HPO_PARAMS_CACHE)
    # else:
    #     prep_hpo = clone(preprocessor)
    #     Xn = np.asarray(prep_hpo.fit_transform(X_train, y_train_log), dtype=np.float32)
    #     yn = np.asarray(y_train_log, dtype=float)
    #     rng = np.random.default_rng(0)
    #     nsub = min(len(yn), HPO_SUBSAMPLE)
    #     sub = np.sort(rng.choice(len(yn), nsub, replace=False))
    #     Xn, yn = Xn[sub], yn[sub]
    #     rows, curves, chosen = [], {}, {}
    #     for name in HPO_LEARNERS:
    #         print(name)
    #         row = {"Learner": name}
    #         row["Default"], _ = hpo_cv_rmse(hpo_make(name, None, 0), Xn, yn, HPO_FOLDS[name])
    #         res = {}
    #         for method in ["random", "tpe", "cmaes"]:
    #             print(method)
    #             vals = []
    #             for s in HPO_SEEDS:
    #                 (r, p), h = hpo_optimize(name, method, Xn, yn, s,HPO_BUDGET,HPO_SPACES,HPO_FOLDS)
    #                 vals.append(r)
    #                 curves[(name, method, s)] = h
    #                 if method == "cmaes" and (name not in chosen or r < chosen[name][0]):
    #                     chosen[name] = (r, p)
    #                 print(f"{name} {method} seed={s} RMSE={r:.4f}")
    #             res[method] = vals
    #             row[method] = f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1) if len(vals)>1 else 0:.4f}"
    #         if name in HPO_CAPACITY:
    #             cap = HPO_CAPACITY[name]
    #             m = hpo_make(name, {cap: chosen[name][1][cap]}, 0)
    #             row["Capacity-matched default"], _ = hpo_cv_rmse(m, Xn, yn, HPO_FOLDS[name])
    #         best_alt = min(np.mean(res["random"]), np.mean(res["tpe"]))
    #         row["CMA-ES minus best alternative"] = np.mean(res["cmaes"]) - best_alt
    #         row["seed SD (CMA-ES)"] = np.std(res["cmaes"], ddof=1)
    #         rows.append(row)
    #     t4 = pd.DataFrame(rows)
    #     t4.to_csv(HPO_TABLE4_CACHE, index=False)
    #     hpo_plot_convergence(curves, HPO_LEARNERS, HPO_SEEDS)
    #     json.dump({k: v[1] for k, v in chosen.items()}, open(HPO_PARAMS_CACHE, "w"), indent=1, default=str)
    #     print("Wrote Table4_hpo_comparison.csv, Figure5_convergence.png and TableS8_cmaes_params.json from this run.")
    # display(t4)

    #Table5
    def cached_cmaes(name, compute_fn):
        """Cache a CMA-ES (best_params, best_score) result to disk via joblib.

        Mirrors the eval_*.npy caching above so a multi-hour CMA-ES search is not
        repeated on every re-run. The cache filename is new (cmaes_best_params_*),
        so it can never silently reuse a hardcoded literal from the pre-revision
        (random-split, shuffled-KFold) search -- the first run under this
        notebook's chronological / leakage-safe protocol always recomputes it.
        """
        path = f"cmaes_best_params_{name}.pkl"
        if os.path.exists(path):
            cached = joblib.load(path)
            print(f"{name}: loaded cached CMA-ES result from {path}")
            return cached["params"], cached["score"]
        params, score = compute_fn()
        joblib.dump({"params": params, "score": score}, path)
        print(f"{name}: computed and cached CMA-ES result to {path}")
        return params, score

    def transform_xgb(params):
        """
        Maps a normalized parameter vector (values in [0, 1]) to XGBoost hyperparameters.

        Each element of the input vector controls a specific hyperparameter, which is transformed
        using nonlinear scaling, clipping, and domain-specific constraints to ensure valid and
        effective values for model training.

        The function returns a dictionary of tuned XGBoost parameters for use in optimization.
        """
        params = 1 / (1 + np.exp(-params))

        # learning rate: 0.003 ~ 0.2 (log scale)
        lr = -2.5 + 1.8 * params[0]
        learning_rate = np.clip(10 ** lr, 0.003, 0.2)

        # max depth: 3 ~ 12
        max_depth = int(np.round(3 + 9 * params[1]))
        max_depth = np.clip(max_depth, 3, 12)

        # n_estimators: 300 ~ 3000
        n_estimators = int(np.round(300 + 2700 * params[2]))
        n_estimators = np.clip(n_estimators, 300, 3000)

        # subsample: 0.5 ~ 1
        subsample = np.clip(0.5 + 0.5 * params[3], 0.5, 1.0)

        # colsample_bytree: 0.4 ~ 1
        colsample_bytree = np.clip(0.4 + 0.6 * params[4], 0.4, 1.0)

        # min_child_weight: 1 ~ 20
        min_child_weight = np.clip(1 + 19 * params[5], 1, 20)

        # gamma: 0 ~ 5
        gamma = np.clip(5 * params[6], 0, 5)

        # reg_alpha: 1e-6 ~ 1 (log scale)
        reg_alpha = np.clip(10 ** (-6 + 6 * params[7]), 1e-6, 1)

        # reg_lambda: 1e-3 ~ 100 (log scale)
        reg_lambda = np.clip(10 ** (-3 + 5 * params[8]), 1e-3, 100)

        return {
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "n_estimators": n_estimators,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "min_child_weight": min_child_weight,
            "gamma": gamma,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda
        }


    def evaluate_solution_xgb(params, X, y, seed=42):

        """ Evaluate one hyperparameter candidate
        by running 3-fold CV with the given seed,
        training an XGBoost regressor on each fold,
        and returning the mean RMSE."""

        hp = transform_xgb(params)
        kf = TimeSeriesSplit(n_splits=3)
        scores = []

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
            y_train, y_val = y[train_idx].copy(), y[val_idx].copy()

            model = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('xgb', XGBRegressor(
                    **hp,
                    objective="reg:squarederror",
                    n_jobs=1,
                    random_state=seed,
                    verbosity=0
                ))
            ])

            model.fit(X_train, y_train,)
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            scores.append(rmse)

        return np.mean(scores)


    def run_cmaes_xgb(X, y, generations=20, population_size=15):

        """ Run CMA-ES hyperparameter optimization
        to minimize mean CV RMSE.
        Iteratively samples candidates,
        evaluates them via evaluate_solution,
        and tracks the best result."""

        dim = 9
        es = CMAEvolutionStrategy(
            np.zeros(dim),
            0.5,
            {"popsize": population_size, "seed": 42, "verbose": -1}
        )

        best_params = None
        best_score = float("inf")

        for gen in range(generations):
            solutions = es.ask()

            fitnesses = Parallel(n_jobs=-1)(
                delayed(evaluate_solution_xgb)(s, X, y) for s in solutions
            )

            es.tell(solutions, fitnesses)

            idx = int(np.argmin(fitnesses))
            if fitnesses[idx] < best_score:
                best_score = fitnesses[idx]
                best_params = solutions[idx]

            print(f"Generation {gen}: Best RMSE = {fitnesses[idx]:.4f}")

        return transform_xgb(best_params), best_score

    sample_idx = np.random.RandomState(42).choice(len(X_train), min(200000, len(X_train)), replace=False)
    sample_idx = np.sort(sample_idx)
    X_sample = X_train.iloc[sample_idx]
    y_sample = np.asarray(y_train_log)[sample_idx]
    best_params_xgb, best_rmse_xgb = cached_cmaes("xgb", lambda: run_cmaes_xgb(X_sample, y_sample))
    best_params, best_rmse = best_params_xgb, best_rmse_xgb  # kept for the print block below

    param_names = [
        "learning_rate",
        "max_depth",
        "n_estimators",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "gamma",
        "reg_alpha",
        "reg_lambda"
    ]


    print("\n--- Optimization Results ---")
    print("\nBest Parameters:")
    for name, value in best_params.items():
        print(f"{name}: {float(value)}")

    print(f"\nBest RMSE: {best_rmse:.4f}")

    # cross-validation
    kf = TimeSeriesSplit(n_splits=5)

    # Define final XGBoost model using the CMA-ES parameters re-tuned above
    # (chronological TimeSeriesSplit, leakage-safe preprocessor) -- NOT the
    # pre-revision hardcoded literals.
    final_xgb = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('xgb', XGBRegressor(**best_params_xgb, objective="reg:squarederror", random_state=42, verbosity=0))
    ])


    # Evaluation metrics
    scorings = {
        "r2": "r2",
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": mape_orig_scorer,
    }

    if os.path.exists("eval_final_xgb.npy"):
        saved = np.load("eval_final_xgb.npy", allow_pickle=True).item()
        r2_final_xgb = saved["r2"]
        rmse_final_xgb = saved["rmse"]
        mae_final_xgb = saved["mae"]
        mape_final_xgb = saved["mape"]
        print("final_xgb: loaded from cache")
    else:
        # Run cross-validation
        cv_results = cross_validate(
            final_xgb,
            X_train, y_train_log,
            cv=kf,
            scoring=scorings,
            n_jobs=-1
        )
        r2_final_xgb = cv_results['test_r2']
        rmse_final_xgb = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_xgb  = -cv_results['test_neg_mae']
        mape_final_xgb = -cv_results['test_neg_mape']

        np.save("eval_final_xgb.npy", {
            "r2": r2_final_xgb, "rmse": rmse_final_xgb,
            "mae": mae_final_xgb, "mape": mape_final_xgb
        })
        print("final_xgb: computed and saved")

    # Results for each fold
    print("R2 per fold:", r2_final_xgb)
    print("RMSE per fold:", rmse_final_xgb)
    print("MAE per fold:", mae_final_xgb)
    print("MAPE per fold:", mape_final_xgb)

    # Print summary (mean + standard deviation)
    print("\nSummary:")
    print(f"R2  : mean={r2_final_xgb.mean():.4f}, std={r2_final_xgb.std():.4f}")
    print(f"RMSE: mean={rmse_final_xgb.mean():.4f}, std={rmse_final_xgb.std():.4f}")
    print(f"MAE : mean={mae_final_xgb.mean():.4f}, std={mae_final_xgb.std():.4f}")
    print(f"MAPE: mean={mape_final_xgb.mean():.4f}, std={mape_final_xgb.std():.4f}")

    def transform_knn(params):

        params = 1 / (1 + np.exp(-params))

        # n_neighbors (log scale)
        n_neighbors = int(np.exp(
            np.log(5) +
            params[0] * (np.log(2000) - np.log(5))
        ))

        n_neighbors = np.clip(n_neighbors, 5, 2000)

        # weights
        weights = "distance" if params[1] > 0.25 else "uniform"

        # algorithm
        algorithms = ["brute", "auto"]

        algo_idx = min(
            int(params[2] * len(algorithms)),
            len(algorithms) - 1
        )

        algorithm = algorithms[algo_idx]

        # leaf size
        leaf_size = int(np.exp(
            np.log(20) +
            params[3] * (np.log(200) - np.log(20))
        ))

        leaf_size = np.clip(leaf_size, 20, 200)

        # metric
        p = 1 if params[4] < 0.1 else 2

        return {
            "n_neighbors": n_neighbors,
            "weights": weights,
            "algorithm": algorithm,
            "leaf_size": leaf_size,
            "p": p
        }


    def evaluate_solution_knn(params, X, y, seed=42):

        hp = transform_knn(params)

        kf = TimeSeriesSplit(n_splits=3)
        scores = []

        for train_idx, val_idx in kf.split(X):

            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('knn', KNeighborsRegressor(
                    **hp,
                    n_jobs=1
                ))
            ])


            model.fit(X_train, y_train)

            preds = model.predict(X_val)

            rmse = np.sqrt(mean_squared_error(y_val, preds))

            scores.append(rmse)

        return np.mean(scores)


    def run_cmaes_knn(X, y, generations=15, population_size=10):

        dim = 5

        es = CMAEvolutionStrategy(
            np.zeros(dim),
            0.5,
            {
                "popsize": population_size,
                "seed": 42,
                "verbose": -1
            }
        )

        best_params = None
        best_score = float("inf")

        for gen in range(generations):

            solutions = es.ask()

            fitnesses = Parallel(n_jobs=-1)(
                delayed(evaluate_solution_knn)(s, X, y)
                for s in solutions
            )

            es.tell(solutions, fitnesses)

            idx = np.argmin(fitnesses)

            if fitnesses[idx] < best_score:
                best_score = fitnesses[idx]
                best_params = solutions[idx]

            print(f"Generation {gen}: Best RMSE = {fitnesses[idx]:.4f}")

        return transform_knn(best_params), best_score

    # sample for optimization
    sample_idx = np.random.RandomState(42).choice(
        len(X_train),
        min(200000, len(X_train)),
        replace=False
    )

    sample_idx = np.sort(sample_idx)
    X_sample = X_train.iloc[sample_idx]
    y_sample = np.asarray(y_train_log)[sample_idx]

    # run optimization
    best_params_knn, best_rmse_knn = cached_cmaes("knn", lambda: run_cmaes_knn(
        X_sample,
        y_sample
    ))

    print("\n--- KNN Optimization Results ---")

    for name, value in best_params_knn.items():
        print(f"{name}: {value}")

    print(f"\nBest RMSE: {best_rmse_knn:.4f}")

    # cross-validation
    kf = TimeSeriesSplit(n_splits=5)

    # Define final KNN model using the CMA-ES parameters re-tuned above.
    final_knn = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('knn', KNeighborsRegressor(**best_params_knn))
    ])


    # Evaluation metrics
    scorings = {
        "r2": "r2",
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": mape_orig_scorer,
    }

    if os.path.exists("eval_final_knn.npy"):
        saved = np.load("eval_final_knn.npy", allow_pickle=True).item()
        r2_final_knn = saved["r2"]
        rmse_final_knn = saved["rmse"]
        mae_final_knn = saved["mae"]
        mape_final_knn = saved["mape"]
        print("final_knn: loaded from cache")
    else:
        # Run cross-validation
        cv_results = cross_validate(
            final_knn,
            X_train, y_train_log,
            cv=kf,
            scoring=scorings,
            n_jobs=-1
        )
        r2_final_knn = cv_results['test_r2']
        rmse_final_knn = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_knn = -cv_results['test_neg_mae']
        mape_final_knn = -cv_results['test_neg_mape']

        np.save("eval_final_knn.npy", {
            "r2": r2_final_knn, "rmse": rmse_final_knn,
            "mae": mae_final_knn, "mape": mape_final_knn
        })
        print("final_knn: computed and saved")


    # Results for each fold
    print("R2 per fold:", r2_final_knn)
    print("RMSE per fold:", rmse_final_knn)
    print("MAE per fold:", mae_final_knn)
    print("MAPE per fold:", mape_final_knn)

    # Print summary (mean + standard deviation)
    print("\nSummary:")
    print(f"R2  : mean={r2_final_knn.mean():.4f}, std={r2_final_knn.std():.4f}")
    print(f"RMSE: mean={rmse_final_knn.mean():.4f}, std={rmse_final_knn.std():.4f}")
    print(f"MAE : mean={mae_final_knn.mean():.4f}, std={mae_final_knn.std():.4f}")
    print(f"MAPE: mean={mape_final_knn.mean():.4f}, std={mape_final_knn.std():.4f}")



    def transform_lgbm(params):
        """
        Maps a normalized parameter vector (values in [0, 1]) to LightGBM hyperparameters.

        Each element of the input vector controls a specific hyperparameter, which is transformed
        using nonlinear scaling, clipping, and domain-specific constraints to ensure valid and
        effective values for model training.

        The function returns a dictionary of tuned LightGBM parameters for use in optimization.
        """
        params = 1 / (1 + np.exp(-params))

        lr = -2.5 + 1.5 * params[0]
        learning_rate = np.clip(10 ** lr, 1e-3, 0.2)

        max_depth = int(np.clip(3 + 12 * params[1], 3, 15))
        n_estimators = int(np.clip(500 + 2500 * params[2], 500, 3000))

        subsample = np.clip(0.6 + 0.4 * params[3], 0.6, 1.0)
        colsample_bytree = np.clip(0.4 + 0.6 * params[4], 0.4, 1.0)

        min_child_samples = int(np.clip(5 + 95 * params[5], 5, 100))
        min_split_gain = np.clip(5 * params[6], 0, 5)

        reg_alpha = np.clip(10 ** (-5 + 5 * params[7]), 1e-5, 1)
        reg_lambda = np.clip(10 ** (-3 + 5 * params[8]), 1e-3, 100)

        num_leaves_cap = min(512, 2 ** max_depth)  # hard cap to avoid extreme trees
        num_leaves = int(np.clip(2 + params[9] * (num_leaves_cap - 2), 2, num_leaves_cap))

        return {
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "n_estimators": n_estimators,
            "subsample": subsample,
            "subsample_freq": 1,  # LightGBM ignores `subsample` unless subsample_freq > 0
            "colsample_bytree": colsample_bytree,
            "min_child_samples": min_child_samples,
            "min_split_gain": min_split_gain,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "num_leaves": num_leaves,
        }



    def evaluate_solution_lgbm(params, X, y, seed=42):

        """ Evaluate one hyperparameter candidate
        by running 3-fold CV with the given seed,
        training an LightGBM regressor on each fold,
        and returning the mean RMSE."""

        hp = transform_lgbm(params)
        kf = TimeSeriesSplit(n_splits=3)
        scores = []

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
            y_train, y_val = y[train_idx].copy(), y[val_idx].copy()

            model = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('lgb', LGBMRegressor(
                    **hp,
                    objective="regression",
                    n_jobs=1,
                    random_state=seed,
                    boosting_type='gbdt',
                    verbose=-1
                ))
            ])

            model.fit(X_train, y_train,)
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            scores.append(rmse)

        return np.mean(scores)



    def run_cmaes_lgbm(X, y, generations=20, population_size=15):

        """ Run CMA-ES hyperparameter optimization
        to minimize mean CV RMSE.
        Iteratively samples candidates,
        evaluates them via evaluate_solution,
        and tracks the best result."""

        dim = 10
        es = CMAEvolutionStrategy(
            np.zeros(dim),
            0.5,
            {
                "popsize": population_size,
                "seed": 42,
                "verbose": -1
            }
        )

        best_params = None
        best_score = float("inf")

        for gen in range(generations):
            solutions = es.ask()

            fitnesses = Parallel(n_jobs=-1)(
                delayed(evaluate_solution_lgbm)(s, X, y) for s in solutions
            )

            es.tell(solutions, fitnesses)

            idx = np.argmin(fitnesses)

            if fitnesses[idx] < best_score:
                best_score = fitnesses[idx]
                best_params = solutions[idx]

            print(f"Generation {gen}: Best RMSE = {fitnesses[idx]:.4f}")

        return transform_lgbm(best_params), best_score


    sample_idx = np.random.RandomState(42).choice(len(X_train), min(200000, len(X_train)), replace=False)
    sample_idx = np.sort(sample_idx)
    X_sample = X_train.iloc[sample_idx]
    y_sample = np.asarray(y_train_log)[sample_idx]
    best_params_lgbm, best_rmse_lgbm = cached_cmaes("lgbm", lambda: run_cmaes_lgbm(X_sample, y_sample))
    best_params, best_rmse = best_params_lgbm, best_rmse_lgbm  # kept for the print block below

    param_names = [
        "learning_rate",
        "max_depth",
        "n_estimators",
        "subsample",
        "colsample_bytree",
        "min_child_samples",
        "min_split_gain",
        "reg_alpha",
        "reg_lambda",
        "num_leaves"
    ]

    print("\nBest Parameters:")
    for name, value in best_params.items():
        print(f"{name}: {float(value)}")

    print(f"\nBest RMSE: {best_rmse:.4f}")

    # cross-validation
    kf = TimeSeriesSplit(n_splits=5)

    # Define final LightGBM model using the CMA-ES parameters re-tuned above.
    final_lgbm = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('lgbm', LGBMRegressor(**best_params_lgbm, verbose=-1, random_state=42))
    ])


    # Evaluation metrics
    scorings = {
        "r2": "r2",
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": mape_orig_scorer,
    }

    if os.path.exists("eval_final_lgbm.npy"):
        saved = np.load("eval_final_lgbm.npy", allow_pickle=True).item()
        r2_final_lgbm = saved["r2"]
        rmse_final_lgbm = saved["rmse"]
        mae_final_lgbm = saved["mae"]
        mape_final_lgbm = saved["mape"]
        print("final_lgbm: loaded from cache")
    else:
        # Run cross-validation
        cv_results = cross_validate(
            final_lgbm,
            X_train, y_train_log,
            cv=kf,
            scoring=scorings,
            n_jobs=-1
        )
        r2_final_lgbm = cv_results['test_r2']
        rmse_final_lgbm = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_lgbm  = -cv_results['test_neg_mae']
        mape_final_lgbm = -cv_results['test_neg_mape']

        np.save("eval_final_lgbm.npy", {
            "r2": r2_final_lgbm, "rmse": rmse_final_lgbm,
            "mae": mae_final_lgbm, "mape": mape_final_lgbm
        })
        print("final_lgbm: computed and saved")


    # Results for each fold
    print("R2 per fold:", r2_final_lgbm)
    print("RMSE per fold:", rmse_final_lgbm)
    print("MAE per fold:", mae_final_lgbm)
    print("MAPE per fold:", mape_final_lgbm)

    # Print summary (mean + standard deviation)
    print("\nSummary:")
    print(f"R2  : mean={r2_final_lgbm.mean():.4f}, std={r2_final_lgbm.std():.4f}")
    print(f"RMSE: mean={rmse_final_lgbm.mean():.4f}, std={rmse_final_lgbm.std():.4f}")
    print(f"MAE : mean={mae_final_lgbm.mean():.4f}, std={mae_final_lgbm.std():.4f}")
    print(f"MAPE: mean={mape_final_lgbm.mean():.4f}, std={mape_final_lgbm.std():.4f}")


    def transform_cat(params):
        """
        Maps a normalized parameter vector (values in [0, 1]) to CatBoost hyperparameters.

        Each element of the input vector controls a specific hyperparameter, which is transformed
        using nonlinear scaling, clipping, and domain-specific constraints to ensure valid and
        effective values for model training.

        The function returns a dictionary of tuned Gradient CatBoost for use in optimization.
        """
        params = 1 / (1 + np.exp(-params))

        # learning rate: 1e-3 to 0.3 (log scale)
        learning_rate = np.clip(10 ** (-3 + 3 * params[0]), 1e-3, 0.3)

        # tree depth: 4 to 14
        depth = int(np.clip(4 + 10 * params[1], 4, 14))

        # number of trees: 500 to 3000
        iterations = int(np.clip(500 + 2500 * params[2], 500, 3000))

        # L2 regularization: 1 to 50
        l2_leaf_reg = np.clip(1 + 49 * params[3], 1, 50)

        # randomness strength: 0 to 2
        random_strength = np.clip(0 + 2 * params[4], 0, 2)

        # bagging temperature: 0 to 2
        bagging_temperature = np.clip(0 + 2 * params[5], 0, 2)

        # feature sampling per level: 0.5 to 1.0
        colsample_bylevel = np.clip(0.5 + 0.5 * params[6], 0.5, 1.0)

        # minimum samples per leaf: 1 to 100
        min_data_in_leaf = int(np.clip(1 + 99 * params[7], 1, 100))

        return {
            "learning_rate": learning_rate,
            "depth": depth,
            "iterations": iterations,
            "l2_leaf_reg": l2_leaf_reg,
            "random_strength": random_strength,
            "bagging_temperature": bagging_temperature,
            "colsample_bylevel": colsample_bylevel,
            "min_data_in_leaf": min_data_in_leaf
        }


    def evaluate_solution_cat(params, X, y, seed=42):
        """Evaluate one hyperparameter candidate by running 3-fold CV with the
        given seed. Uses the SAME leakage-safe preprocessor (numeric / ordered
        target-encoded input) as every other learner, matching
        revision_analyses.py's make(): CatBoost's native categorical handling is
        not used here, so the CMA-ES fitness is directly comparable across
        learners (identical data/transform/fitness, as the reference requires).
        """

        hp = transform_cat(params)
        kf = TimeSeriesSplit(n_splits=3)
        scores = []

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
            y_train, y_val = y[train_idx].copy(), y[val_idx].copy()

            cb_params = dict(hp)
            cb_params["bootstrap_type"] = "Bayesian"
            cb_params["grow_policy"] = "Depthwise"
            model = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('cat', CatBoostRegressor(**cb_params, loss_function="RMSE",
                                          random_seed=seed, verbose=0, thread_count=1)),
            ])

            model.fit(X_train, y_train)

            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            scores.append(rmse)

        return np.mean(scores)


    def run_cmaes_cat(X, y, generations=15, population_size=10):

        """ Run CMA-ES hyperparameter optimization
        to minimize mean CV RMSE.
        Iteratively samples candidates,
        evaluates them via evaluate_solution,
        and tracks the best result."""

        dim = 8
        es = CMAEvolutionStrategy(
            np.zeros(dim),
            0.5,
            {
                "popsize": population_size,
                "seed": 42,
                "verbose": -1
            }
        )

        best_params = None
        best_score = float("inf")

        for gen in range(generations):
            solutions = es.ask()

            fitnesses = Parallel(n_jobs=-1)(
                delayed(evaluate_solution_cat)(s, X, y) for s in solutions
            )

            es.tell(solutions, fitnesses)

            idx = np.argmin(fitnesses)

            if fitnesses[idx] < best_score:
                best_score = fitnesses[idx]
                best_params = solutions[idx]

            print(f"Generation {gen}: Best RMSE = {fitnesses[idx]:.4f}")

        return transform_cat(best_params), best_score


    sample_idx = np.random.RandomState(42).choice(len(X_train), min(200000, len(X_train)), replace=False)
    sample_idx = np.sort(sample_idx)
    X_sample = X_train.iloc[sample_idx]
    y_sample = np.asarray(y_train_log)[sample_idx]
    best_params_cat, best_rmse_cat = cached_cmaes("cat", lambda: run_cmaes_cat(X_sample, y_sample))
    # CatBoost casts np.float64 -> float internally, which breaks sklearn's clone() check.
    # Convert to native Python types (also fixes values loaded from an old cache).
    best_params_cat = {k: (v.item() if isinstance(v, np.generic) else v)
                       for k, v in best_params_cat.items()}
    best_params, best_rmse = best_params_cat, best_rmse_cat

    param_names = [
        "learning_rate",
        "depth",
        "iterations",
        "l2_leaf_reg",
        "random_strength",
        "bagging_temperature",
        "colsample_bylevel",
        "min_data_in_leaf"
    ]

    print("\nBest Parameters:")
    for name, value in best_params.items():
        print(f"{name}: {float(value)}")

    print(f"\nBest RMSE: {best_rmse:.4f}")

    # cross-validation
    kf = TimeSeriesSplit(n_splits=5)

    # Define CatBoost model using the CMA-ES parameters re-tuned above.
    # Uses the shared leakage-safe preprocessor (numeric input), matching
    # revision_analyses.py's make() -- not CatBoost's native categorical
    # handling, which this standalone section used before this fix (cell 120,
    # the Stacking block, already used the shared preprocessor; this cell now
    # matches it instead of diverging).
    _cat_params = dict(best_params_cat)
    _cat_params["bootstrap_type"] = "Bayesian"
    _cat_params["grow_policy"] = "Depthwise"
    final_cat = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('cat', CatBoostRegressor(**_cat_params, loss_function="RMSE", random_state=42, verbose=0, thread_count=-1))
    ])

    # Evaluation metrics
    scorings = {
        "r2": "r2",
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": mape_orig_scorer,
    }

    if os.path.exists("eval_final_cat.npy"):
        saved = np.load("eval_final_cat.npy", allow_pickle=True).item()
        r2_final_cat   = saved["r2"]
        rmse_final_cat = saved["rmse"]
        mae_final_cat  = saved["mae"]
        mape_final_cat = saved["mape"]
        print("cat: loaded from cache")
    else:
        # Run cross-validation (same pattern as every other learner now).
        cv_results = cross_validate(
            final_cat,
            X_train, y_train_log,
            cv=kf,
            scoring=scorings,
            n_jobs=-1
        )
        r2_final_cat = cv_results['test_r2']
        rmse_final_cat = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_cat  = -cv_results['test_neg_mae']
        mape_final_cat = -cv_results['test_neg_mape']

        np.save("eval_final_cat.npy", {
            "r2": r2_final_cat, "rmse": rmse_final_cat,
            "mae": mae_final_cat, "mape": mape_final_cat
        })
        print("cat: computed and saved")

    # Results for each fold
    print("R2 per fold:", r2_final_cat)
    print("RMSE per fold:", rmse_final_cat)
    print("MAE per fold:", mae_final_cat)
    print("MAPE per fold:", mape_final_cat)

    # Summary
    print("\nSummary:")
    print(f"R2  : mean={r2_final_cat.mean():.4f}, std={r2_final_cat.std():.4f}")
    print(f"RMSE: mean={rmse_final_cat.mean():.4f}, std={rmse_final_cat.std():.4f}")
    print(f"MAE : mean={mae_final_cat.mean():.4f}, std={mae_final_cat.std():.4f}")
    print(f"MAPE: mean={mape_final_cat.mean():.4f}, std={mape_final_cat.std():.4f}")

    def transform_gbr(params):
        """
        Maps a normalized parameter vector (values in [0, 1]) to Gradient Boosting Regressor hyperparameters.

        Each element of the input vector controls a specific hyperparameter, which is transformed
        using nonlinear scaling, clipping, and domain-specific constraints to ensure valid and
        effective values for model training.

        The function returns a dictionary of tuned Gradient Boosting Regressor parameters for use in optimization.
        """

        params = 1 / (1 + np.exp(-params))

        # learning rate: ~0.005 to 0.1
        lr = -2.3 + 1.3 * params[0]
        learning_rate = np.clip(10 ** lr, 0.005, 0.1)

        # tree depth: 2 to 8
        max_depth = int(np.round(2 + 6 * params[1]))
        max_depth = np.clip(max_depth, 2, 8)

        # number of boosting stages
        n_estimators = int(np.round(300 + 1700 * params[2]))
        n_estimators = np.clip(n_estimators, 300, 2000)

        # row sampling
        subsample = np.clip(0.5 + 0.5 * params[3], 0.5, 1.0)

        # minimum samples for split
        min_samples_split = int(np.round(2 + 48 * params[4]))
        min_samples_split = np.clip(min_samples_split, 2, 50)

        # minimum samples in leaf
        min_samples_leaf = int(np.round(1 + 29 * params[5]))
        min_samples_leaf = np.clip(min_samples_leaf, 1, 30)

        # max features fraction
        max_features = np.clip(0.4 + 0.6 * params[6], 0.4, 1.0)

        return {
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "n_estimators": n_estimators,
            "subsample": subsample,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features
        }



    def evaluate_solution_gbr(params, X, y, seed=42):

        """ Evaluate one hyperparameter candidate
        by running 3-fold CV with the given seed,
        training an Gradient Boosting Regressor on each fold,
        and returning the mean RMSE.
        """

        hp = transform_gbr(params)
        kf = TimeSeriesSplit(n_splits=3)
        scores = []

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
            y_train, y_val = y[train_idx].copy(), y[val_idx].copy()

            # Revision fix: use the SAME leakage-safe preprocessor as every other
            # learner (previously this cell built its own local ColumnTransformer
            # around the unused/legacy categorical_pipeline, which is not an
            # ordered encoder and broke the equal-footing CMA-ES comparison).
            model = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('gbr', GradientBoostingRegressor(**hp, random_state=seed)),
            ])

            model.fit(X_train, y_train)

            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            scores.append(rmse)

        return np.mean(scores)



    def run_cmaes_gbr(X, y, generations=15, population_size=10):

        """ Run CMA-ES hyperparameter optimization
        to minimize mean CV RMSE.
        Iteratively samples candidates,
        evaluates them via evaluate_solution,
        and tracks the best result."""

        dim = 7
        es = CMAEvolutionStrategy(
            np.zeros(dim),
            0.5,
            {
                "popsize": population_size,
                "seed": 42,
                "verbose": -1
            }
        )

        best_params = None
        best_score = float("inf")

        for gen in range(generations):
            solutions = es.ask()

            fitnesses = Parallel(n_jobs=-1)(
                delayed(evaluate_solution_gbr)(s, X, y) for s in solutions
            )

            es.tell(solutions, fitnesses)

            idx = np.argmin(fitnesses)

            if fitnesses[idx] < best_score:
                best_score = fitnesses[idx]
                best_params = solutions[idx]

            print(f"Generation {gen}: Best RMSE = {fitnesses[idx]:.4f} ")

        return transform_gbr(best_params), best_score


    sample_idx = np.random.RandomState(42).choice(len(X_train), min(200000, len(X_train)), replace=False)
    sample_idx = np.sort(sample_idx)
    X_sample = X_train.iloc[sample_idx]
    y_sample = np.asarray(y_train_log)[sample_idx]
    best_params_gbr, best_rmse_gbr = cached_cmaes("gbr", lambda: run_cmaes_gbr(X_sample, y_sample))
    best_params, best_rmse = best_params_gbr, best_rmse_gbr  # kept for the print block below

    param_names = [
        "learning_rate",
        "max_depth",
        "n_estimators",
        "subsample",
        "min_samples_split",
        "min_samples_leaf",
        "max_features"
    ]

    print("\n--- Optimization Results ---")
    print("\nBest Parameters:")
    for name, value in best_params.items():
        print(f"{name}: {float(value)}")

    print(f"\nBest RMSE: {best_rmse:.4f}")

    # cross-validation
    kf = TimeSeriesSplit(n_splits=5)

    # Define final Gradient Boosting Regressor model using the CMA-ES parameters
    # re-tuned above (chronological TimeSeriesSplit, leakage-safe preprocessor).
    final_gbr = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('gbr', GradientBoostingRegressor(**best_params_gbr, random_state=42))
    ])


    # Evaluation metrics
    scorings = {
        "r2": "r2",
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": mape_orig_scorer,
    }

    if os.path.exists("eval_final_gbr.npy"):
        saved = np.load("eval_final_gbr.npy", allow_pickle=True).item()
        r2_final_gbr = saved["r2"]
        rmse_final_gbr = saved["rmse"]
        mae_final_gbr = saved["mae"]
        mape_final_gbr = saved["mape"]
        print("final_gbr: loaded from cache")
    else:
        # Run cross-validation
        cv_results = cross_validate(
            final_gbr,
            X_train, y_train_log,
            cv=kf,
            scoring=scorings,
            n_jobs=-1
        )
        r2_final_gbr = cv_results['test_r2']
        rmse_final_gbr = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_gbr  = -cv_results['test_neg_mae']
        mape_final_gbr = -cv_results['test_neg_mape']

        np.save("eval_final_gbr.npy", {
            "r2": r2_final_gbr, "rmse": rmse_final_gbr,
            "mae": mae_final_gbr, "mape": mape_final_gbr
        })
        print("final_gbr: computed and saved")

    # Results for each fold
    print("R2 per fold:", r2_final_gbr)
    print("RMSE per fold:", rmse_final_gbr)
    print("MAE per fold:", mae_final_gbr)
    print("MAPE per fold:", mape_final_gbr)

    # Print summary (mean + standard deviation)
    print("\nSummary:")
    print(f"R2  : mean={r2_final_gbr.mean():.4f}, std={r2_final_gbr.std():.4f}")
    print(f"RMSE: mean={rmse_final_gbr.mean():.4f}, std={rmse_final_gbr.std():.4f}")
    print(f"MAE : mean={mae_final_gbr.mean():.4f}, std={mae_final_gbr.std():.4f}")
    print(f"MAPE: mean={mape_final_gbr.mean():.4f}, std={mape_final_gbr.std():.4f}")

    def transform_linear(params, model_type):
        params = 1 / (1 + np.exp(-params))

        alpha = 10 ** (-4 + 6 * params[0])
        alpha = max(alpha, 1e-4)

        res = {"alpha": alpha}

        if model_type == 'enet':
            res["l1_ratio"] = np.clip(params[1], 0.01, 0.99)

        return res


    def evaluate_linear(params, X, y, model_type):
        hp = transform_linear(params, model_type)
        kf = TimeSeriesSplit(n_splits=5)

        if model_type == 'ridge': model = Ridge(**hp, solver="cholesky")
        elif model_type == 'lasso': model = Lasso(**hp, max_iter=10000)
        elif model_type == 'enet': model = ElasticNet(**hp, max_iter=10000)

        pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

        scores = cross_val_score(pipeline, X, y, cv=kf, scoring='neg_mean_squared_error', n_jobs=1)
        return np.sqrt(-np.mean(scores))



    def run_cmaes_linear(X, y, model_type, dim=1):
        es = CMAEvolutionStrategy(np.zeros(dim), 0.5, {"popsize": 8, "seed": 42, "verbose": -1})

        best_params, best_score = None, float("inf")

        for gen in range(10):
            solutions = es.ask()
            fitnesses = [evaluate_linear(s, X, y, model_type) for s in solutions]
            es.tell(solutions, fitnesses)

            idx = np.argmin(fitnesses)
            if fitnesses[idx] < best_score:
                best_score = fitnesses[idx]
                best_params = solutions[idx]

        return transform_linear(best_params, model_type), best_score


    warnings.filterwarnings(
        "ignore",
        message="Initial solution argument x0=.* is 1-dimensional.*",
        category=UserWarning
    )

    sample_idx = np.random.RandomState(42).choice(len(X_train), min(200000, len(X_train)), replace=False)
    sample_idx = np.sort(sample_idx)
    X_sample = X_train.iloc[sample_idx]
    y_sample = np.asarray(y_train_log)[sample_idx]
    best_ridge, score_ridge = cached_cmaes("ridge", lambda: run_cmaes_linear(X_sample, y_sample, 'ridge', dim=1))
    best_lasso, score_lasso = cached_cmaes("lasso", lambda: run_cmaes_linear(X_sample, y_sample, 'lasso', dim=1))
    best_enet, score_enet = cached_cmaes("enet", lambda: run_cmaes_linear(X_sample, y_sample, 'enet', dim=2))

    print(f"Ridge Best Alpha: {best_ridge['alpha']:.6f}, RMSE: {score_ridge:.4f}")
    print(f"Lasso Best Alpha: {best_lasso['alpha']:.6f}, RMSE: {score_lasso:.4f}")
    print(f"ENet Best Alpha: {best_enet['alpha']:.6f}, L1: {best_enet['l1_ratio']:.4f}, RMSE: {score_enet:.4f}")

    # cross-validation
    kf = TimeSeriesSplit(n_splits=5)
    scorings = {
        "r2": "r2",
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": mape_orig_scorer,
    }

    # Ridge Regression -- alpha re-tuned above (best_ridge)
    final_ridge = Pipeline([
        ("preprocessor", preprocessor),
        ("ridge", Ridge(alpha=best_ridge["alpha"], solver="cholesky"))
    ])

    if os.path.exists("eval_final_ridge.npy"):
        saved = np.load("eval_final_ridge.npy", allow_pickle=True).item()
        r2_final_ridge   = saved["r2"]
        rmse_final_ridge = saved["rmse"]
        mae_final_ridge  = saved["mae"]
        mape_final_ridge = saved["mape"]
        print("ridge: loaded from cache")
    else:
        cv_results = cross_validate(
            final_ridge, X_train, y_train_log, cv=kf, scoring=scorings, n_jobs=-1,
        )
        r2_final_ridge   = cv_results['test_r2']
        rmse_final_ridge = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_ridge  = -cv_results['test_neg_mae']
        mape_final_ridge = -cv_results['test_neg_mape']
        np.save("eval_final_ridge.npy", {
            "r2": r2_final_ridge, "rmse": rmse_final_ridge,
            "mae": mae_final_ridge, "mape": mape_final_ridge
        })
        print("ridge: computed and saved")

    print("\n===== Ridge =====")
    print(f"R2  : mean={r2_final_ridge.mean():.4f}, std={r2_final_ridge.std():.4f}")
    print(f"RMSE: mean={rmse_final_ridge.mean():.4f}, std={rmse_final_ridge.std():.4f}")
    print(f"MAE : mean={mae_final_ridge.mean():.4f}, std={mae_final_ridge.std():.4f}")
    print(f"MAPE: mean={mape_final_ridge.mean():.4f}, std={mape_final_ridge.std():.4f}")


    # Lasso Regression -- alpha re-tuned above (best_lasso)
    final_lasso = Pipeline([
        ("preprocessor", preprocessor),
        ("lasso", Lasso(alpha=best_lasso["alpha"], max_iter=10000))
    ])

    if os.path.exists("eval_final_lasso.npy"):
        saved = np.load("eval_final_lasso.npy", allow_pickle=True).item()
        r2_final_lasso   = saved["r2"]
        rmse_final_lasso = saved["rmse"]
        mae_final_lasso  = saved["mae"]
        mape_final_lasso = saved["mape"]
        print("lasso: loaded from cache")
    else:
        cv_results = cross_validate(
            final_lasso, X_train, y_train_log, cv=kf, scoring=scorings, n_jobs=-1,
        )
        r2_final_lasso   = cv_results['test_r2']
        rmse_final_lasso = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_lasso  = -cv_results['test_neg_mae']
        mape_final_lasso = -cv_results['test_neg_mape']
        np.save("eval_final_lasso.npy", {
            "r2": r2_final_lasso, "rmse": rmse_final_lasso,
            "mae": mae_final_lasso, "mape": mape_final_lasso
        })
        print("lasso: computed and saved")

    print("\n===== Lasso =====")
    print(f"R2  : mean={r2_final_lasso.mean():.4f}, std={r2_final_lasso.std():.4f}")
    print(f"RMSE: mean={rmse_final_lasso.mean():.4f}, std={rmse_final_lasso.std():.4f}")
    print(f"MAE : mean={mae_final_lasso.mean():.4f}, std={mae_final_lasso.std():.4f}")
    print(f"MAPE: mean={mape_final_lasso.mean():.4f}, std={mape_final_lasso.std():.4f}")


    # ElasticNet Regression -- alpha/l1_ratio re-tuned above (best_enet)
    final_enet = Pipeline([
        ("preprocessor", preprocessor),
        ("enet", ElasticNet(alpha=best_enet["alpha"], l1_ratio=best_enet["l1_ratio"], max_iter=10000))
    ])

    if os.path.exists("eval_final_enet.npy"):
        saved = np.load("eval_final_enet.npy", allow_pickle=True).item()
        r2_final_enet   = saved["r2"]
        rmse_final_enet = saved["rmse"]
        mae_final_enet  = saved["mae"]
        mape_final_enet = saved["mape"]
        print("enet: loaded from cache")
    else:
        cv_results = cross_validate(
            final_enet, X_train, y_train_log, cv=kf, scoring=scorings, n_jobs=-1,
        )
        r2_final_enet   = cv_results['test_r2']
        rmse_final_enet = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_enet  = -cv_results['test_neg_mae']
        mape_final_enet = -cv_results['test_neg_mape']
        np.save("eval_final_enet.npy", {
            "r2": r2_final_enet, "rmse": rmse_final_enet,
            "mae": mae_final_enet, "mape": mape_final_enet
        })
        print("enet: computed and saved")

    print("\n===== ElasticNet =====")
    print(f"R2  : mean={r2_final_enet.mean():.4f}, std={r2_final_enet.std():.4f}")
    print(f"RMSE: mean={rmse_final_enet.mean():.4f}, std={rmse_final_enet.std():.4f}")
    print(f"MAE : mean={mae_final_enet.mean():.4f}, std={mae_final_enet.std():.4f}")
    print(f"MAPE: mean={mape_final_enet.mean():.4f}, std={mape_final_enet.std():.4f}")

    def transform_ann(params):

        # squash to [0,1]
        params = 1 / (1 + np.exp(-params))

        # hidden layer size (log-scale)
        # 32 -> 256
        hidden_units = int(np.exp(
            np.log(32) +
            params[0] * (np.log(256) - np.log(32))
        ))

        hidden_units = np.clip(hidden_units, 32, 256)

        # number of hidden layers
        # 1 -> 4
        n_layers = int(np.round(1 + 3 * params[1]))
        n_layers = np.clip(n_layers, 1, 4)

        hidden_layer_sizes = tuple([hidden_units] * n_layers)

        # activation
        activations = ["relu", "tanh"]

        activation_idx = min(
            int(params[2] * len(activations)),
            len(activations) - 1
        )

        activation = activations[activation_idx]

        # alpha (L2 regularization) - log scale
        # 1e-4 -> 1e-1
        alpha = np.exp(
            np.log(1e-4) +
            params[3] * (np.log(1e-1) - np.log(1e-4))
        )

        # learning rate init - log scale
        # 1e-5 -> 5e-3
        learning_rate_init = np.exp(
            np.log(1e-5) +
            params[4] * (np.log(5e-3) - np.log(1e-5))
        )

        # batch size
        # 32 -> 512 (log-scale)
        batch_size = int(np.exp(
            np.log(32) +
            params[5] * (np.log(512) - np.log(32))
        ))
        batch_size = np.clip(batch_size, 32, 512)

        # solver
        solvers = ["adam", "sgd"]
        solver_idx = min(
            int(params[6] * len(solvers)),
            len(solvers) - 1
        )
        solver = solvers[solver_idx]

        return {
            "hidden_layer_sizes": hidden_layer_sizes,
            "activation": activation,
            "solver": solver,
            "alpha": alpha,
            "learning_rate_init": learning_rate_init,
            "batch_size": batch_size,

            # fixed robust settings
            "learning_rate": "adaptive",
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 15,
            "max_iter": 300,
            "shuffle": False,
            "random_state": 42
        }



    def evaluate_solution_ann(params, X, y):

        hp = transform_ann(params)
        kf = TimeSeriesSplit(n_splits=3)
        scores = []

        for train_idx, val_idx in kf.split(X):

            X_train_fold = X.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]

            y_train_fold = y[train_idx]
            y_val_fold = y[val_idx]

            effective_batch_size = min(
                hp["batch_size"],
                int(len(X_train_fold) * 0.9)
            )

            model = Pipeline([
                ("preprocessor", preprocessor),

                ("ann", MLPRegressor(
                    **{
                        **hp,
                        "batch_size": effective_batch_size
                    }
                ))
            ])

            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            warnings.filterwarnings("ignore", category=UserWarning)

            model.fit(X_train_fold, y_train_fold)
            preds = model.predict(X_val_fold)
            rmse = np.sqrt(
                mean_squared_error(
                    y_val_fold,
                    preds
                )
            )

            scores.append(rmse)

        result = np.mean(scores)
        # diverged runs (e.g. sgd) give NaN/inf, which CMA-ES cannot rank
        return float(result) if np.isfinite(result) else 1e3



    def run_cmaes_ann(X, y, generations=15, population_size=12):

        dim = 7
        es = CMAEvolutionStrategy(
            np.zeros(dim),
            0.5,
            {
                "popsize": population_size,
                "seed": 42,
                "verbose": -1
            }
        )

        best_params = None
        best_score = float("inf")

        for gen in range(generations):

            solutions = es.ask()
            fitnesses = Parallel(n_jobs=-1)(
                delayed(evaluate_solution_ann)(
                    s,
                    X,
                    y
                )
                for s in solutions
            )

            es.tell(solutions, fitnesses)
            idx = np.argmin(fitnesses)

            if fitnesses[idx] < best_score:
                best_score = fitnesses[idx]
                best_params = solutions[idx]

            print(
                f"Generation {gen+1}/{generations} "
                f"| Best RMSE = {fitnesses[idx]:.5f}"
            )

        return transform_ann(best_params), best_score


    # Sampling for Optimization
    sample_idx = np.random.RandomState(42).choice(
        len(X_train),
        min(200000, len(X_train)),
        replace=False
    )

    sample_idx = np.sort(sample_idx)
    X_sample = X_train.iloc[sample_idx]
    y_sample = np.asarray(y_train_log)[sample_idx]

    # Run Optimization
    best_params_ann, best_rmse_ann = cached_cmaes("ann", lambda: run_cmaes_ann(X_sample, y_sample))

    # Results
    print("\n--- ANN Optimization Results ---")

    for name, value in best_params_ann.items():
        print(f"{name}: {value}")

    print(f"\nBest RMSE: {best_rmse_ann:.5f}")

    # cross-validation
    kf = TimeSeriesSplit(n_splits=5)

    # Define final ANN model using the CMA-ES parameters re-tuned above.
    # best_params_ann already carries every MLPRegressor kwarg (including
    # random_state) produced by transform_ann().
    final_ann = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('ann', MLPRegressor(**best_params_ann))
    ])

    scorings = {
        "r2": "r2",
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": mape_orig_scorer,
    }

    if os.path.exists("eval_final_ann.npy"):
        saved = np.load("eval_final_ann.npy", allow_pickle=True).item()
        r2_final_ann = saved["r2"]
        rmse_final_ann = saved["rmse"]
        mae_final_ann = saved["mae"]
        mape_final_ann = saved["mape"]
        print("final_ann: loaded from cache")
    else:
        # Run cross-validation
        cv_results = cross_validate(
            final_ann,
            X_train, y_train_log,
            cv=kf,
            scoring=scorings,
            n_jobs=-1
        )
        r2_final_ann = cv_results['test_r2']
        rmse_final_ann = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_ann  = -cv_results['test_neg_mae']
        mape_final_ann = -cv_results['test_neg_mape']

        np.save("eval_final_ann.npy", {
            "r2": r2_final_ann, "rmse": rmse_final_ann,
            "mae": mae_final_ann, "mape": mape_final_ann
        })
        print("final_ann: computed and saved")


    print("\nSummary for ANN:")
    print(f"R2  : mean={r2_final_ann.mean():.4f}, std={r2_final_ann.std():.4f}")
    print(f"RMSE: mean={rmse_final_ann.mean():.4f}, std={rmse_final_ann.std():.4f}")
    print(f"MAE : mean={mae_final_ann.mean():.4f}, std={mae_final_ann.std():.4f}")
    print(f"MAPE: mean={mape_final_ann.mean():.4f}, std={mape_final_ann.std():.4f}")

    def transform_rf(params):
        """
        Map normalized CMA-ES vector -> RandomForestRegressor hyperparameters
        """

        params = 1 / (1 + np.exp(-params))

        # number of trees
        n_estimators = int(np.round(200 + 1300 * params[0]))
        n_estimators = np.clip(n_estimators, 200, 1500)

        # tree depth
        max_depth = int(np.round(4 + 26 * params[1]))
        max_depth = np.clip(max_depth, 4, 30)

        # max features fraction
        max_features = np.clip(0.2 + 0.8 * params[2], 0.2, 1.0)

        # minimum samples for split
        min_samples_split = int(np.round(2 + 48 * params[3]))
        min_samples_split = np.clip(min_samples_split, 2, 50)

        # minimum samples in leaf
        min_samples_leaf = int(np.round(1 + 29 * params[4]))
        min_samples_leaf = np.clip(min_samples_leaf, 1, 30)

        # bootstrap flag
        bootstrap = params[5] > 0.5

        # subsampling of rows if bootstrap=True
        max_samples = np.clip(0.4 + 0.6 * params[6], 0.4, 1.0) if bootstrap else None

        return {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "max_features": max_features,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "bootstrap": bootstrap,
            "max_samples": max_samples,
            "n_jobs": -1
        }


    def evaluate_solution_rf(params, X, y, seed=42):

        hp = transform_rf(params)
        kf = TimeSeriesSplit(n_splits=3)
        scores = []

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
            y_train, y_val = y[train_idx].copy(), y[val_idx].copy()

            # Revision fix: use the SAME leakage-safe preprocessor as every other
            # learner (previously this cell built its own local ColumnTransformer
            # around the unused/legacy categorical_pipeline).
            model = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('rf', RandomForestRegressor(**{**hp, "n_jobs": 1}, random_state=seed)),
            ])

            model.fit(X_train, y_train)

            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            scores.append(rmse)

        return np.mean(scores)


    def run_cmaes_rf(X, y, generations=15, population_size=10):

        dim = 7
        es = CMAEvolutionStrategy(
            np.zeros(dim),
            0.5,
            {
                "popsize": population_size,
                "seed": 42,
                "verbose": -1
            }
        )

        best_params = None
        best_score = float("inf")

        for gen in range(generations):
            solutions = es.ask()

            fitnesses = Parallel(n_jobs=-1)(
                delayed(evaluate_solution_rf)(s, X, y) for s in solutions
            )

            es.tell(solutions, fitnesses)

            idx = np.argmin(fitnesses)

            if fitnesses[idx] < best_score:
                best_score = fitnesses[idx]
                best_params = solutions[idx]

            print(f"Generation {gen}: Best RMSE = {fitnesses[idx]:.4f}")

        return transform_rf(best_params), best_score


    sample_idx = np.random.RandomState(42).choice(len(X_train), min(200000, len(X_train)), replace=False)
    sample_idx = np.sort(sample_idx)
    X_sample = X_train.iloc[sample_idx]
    y_sample = np.asarray(y_train_log)[sample_idx]
    best_params_rf, best_rmse_rf = cached_cmaes("rf", lambda: run_cmaes_rf(X_sample, y_sample))

    print("\n--- RF Optimization Results ---")
    for name, value in best_params_rf.items():
        print(f"{name}: {value}")

    print(f"\nBest RMSE: {best_rmse_rf:.4f}")


    # cross-validation
    kf = TimeSeriesSplit(n_splits=5)

    # Define Random Forest model using the CMA-ES parameters re-tuned above.
    final_rf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(**best_params_rf, random_state=42))
    ])

    # Evaluation metrics
    scorings = {
        "r2": "r2",
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "neg_mape": mape_orig_scorer,
    }

    if os.path.exists("eval_final_rf.npy"):
        saved = np.load("eval_final_rf.npy", allow_pickle=True).item()
        r2_final_rf = saved["r2"]
        rmse_final_rf = saved["rmse"]
        mae_final_rf = saved["mae"]
        mape_final_rf = saved["mape"]
        print("final_rf: loaded from cache")
    else:
        # Run cross-validation
        cv_results = cross_validate(
            final_rf,
            X_train, y_train_log,
            cv=kf,
            scoring=scorings,
            n_jobs=1
        )
        r2_final_rf = cv_results['test_r2']
        rmse_final_rf = np.sqrt(-cv_results['test_neg_mse'])
        mae_final_rf  = -cv_results['test_neg_mae']
        mape_final_rf = -cv_results['test_neg_mape']

        np.save("eval_final_rf.npy", {
            "r2": r2_final_rf, "rmse": rmse_final_rf,
            "mae": mae_final_rf, "mape": mape_final_rf
        })
        print("final_rf: computed and saved")

    # Results for each fold
    print("R2 per fold:", r2_final_rf)
    print("RMSE per fold:", rmse_final_rf)
    print("MAE per fold:", mae_final_rf)
    print("MAPE per fold:", mape_final_rf)

    # Summary
    print("\nSummary:")
    print(f"R2  : mean={r2_final_rf.mean():.4f}, std={r2_final_rf.std():.4f}")
    print(f"RMSE: mean={rmse_final_rf.mean():.4f}, std={rmse_final_rf.std():.4f}")
    print(f"MAE : mean={mae_final_rf.mean():.4f}, std={mae_final_rf.std():.4f}")
    print(f"MAPE: mean={mape_final_rf.mean():.4f}, std={mape_final_rf.std():.4f}")

    final_xgb = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('xgb', XGBRegressor(**best_params_xgb, objective="reg:squarederror", random_state=42, verbosity=0))
    ])

    final_lgbm = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('lgbm', LGBMRegressor(**best_params_lgbm, verbose=-1, random_state=42))
    ])

    final_cat = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('cat', CatBoostRegressor(
            **best_params_cat,
            bootstrap_type="Bayesian",   # required by bagging_temperature
            grow_policy="Depthwise",     # required by min_data_in_leaf
            loss_function="RMSE",
            random_state=42,
            verbose=0,
            thread_count=-1
        ))
    ])

    final_gbr = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('gbr', GradientBoostingRegressor(**best_params_gbr, random_state=42))
    ])

    final_ridge = Pipeline([
        ("preprocessor", preprocessor),
        ("ridge", Ridge(alpha=best_ridge["alpha"], solver="cholesky"))
    ])

    final_lasso = Pipeline([
        ("preprocessor", preprocessor),
        ("lasso", Lasso(alpha=best_lasso["alpha"], max_iter=10000))
    ])

    final_enet = Pipeline([
        ("preprocessor", preprocessor),
        ("enet", ElasticNet(alpha=best_enet["alpha"], l1_ratio=best_enet["l1_ratio"], max_iter=10000))
    ])

    final_ann = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('ann', MLPRegressor(**best_params_ann))
    ])

    final_knn = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('knn', KNeighborsRegressor(**best_params_knn))
    ])

    final_rf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(**best_params_rf, random_state=42))
    ])

    def build_oof_meta_features(models, X, y, n_splits=5):
        """Forward-chaining OOF predictions. The earliest block has no OOF row (NaN)."""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        y_arr = np.asarray(y)
        meta_X = np.full((len(X), len(models)), np.nan, dtype=float)
        names = list(models.keys())
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr = y_arr[train_idx]
            for j, name in enumerate(names):
                m = clone(models[name])
                m.fit(X_tr, y_tr)
                meta_X[val_idx, j] = m.predict(X_val)
                del m
                gc.collect()
            print(f"OOF fold {fold + 1}/{n_splits} done")
        return meta_X, names


    # All 10 fitted learners (individually reported everywhere, e.g. Table 5).
    base_models = {
        "xgb": final_xgb,
        "lgb": final_lgbm,
        "cat": final_cat,
        "gbr": final_gbr,
        "rf": final_rf,
        "knn": final_knn,
        "ann": final_ann,
        "ridge": final_ridge,
        "lasso": final_lasso,
        "enet": final_enet,
    }
    all_model_order = list(base_models.keys())
    np.save("all_feature_order.npy", np.array(all_model_order))

    # Stacking pool: EXACTLY revision_analyses.py's STACK_POOL (Random Forest,
    # XGBoost, LightGBM, GBR, CatBoost, KNN, ANN, ElasticNet) -- Ridge and Lasso
    # are fit/reported individually above but do not feed the stacker, matching
    # the reference's `pool` (not `learners`) argument to oof_predictions/Stackers.
    STACK_POOL_KEYS = ["rf", "xgb", "lgb", "gbr", "cat", "knn", "ann", "enet"]
    pool_models = {k: base_models[k] for k in STACK_POOL_KEYS}

    STACK_OOF_CACHE = "meta_X_tscv.npy"
    if os.path.exists(STACK_OOF_CACHE):
        meta_X = np.load(STACK_OOF_CACHE)
        print("loaded", STACK_OOF_CACHE)
    else:
        meta_X, _ = build_oof_meta_features(pool_models, X_train, y_train_log, n_splits=5)
        np.save(STACK_OOF_CACHE, meta_X)

    oof_ok = ~np.isnan(meta_X).any(axis=1)
    print(f"OOF rows usable for the meta-learner: {int(oof_ok.sum()):,} / {len(meta_X):,}")

    y_oof = np.asarray(y_train_log)[oof_ok]
    P_oof = meta_X[oof_ok]

    # Three combiners (revision): mean, NNLS, Random Forest -- fit on the 8-model pool.
    nnls_w, _ = nnls(P_oof, y_oof)
    meta_model = RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=50,
        max_features=1.0,
        n_jobs=-1,
        random_state=0,
    )
    meta_model.fit(P_oof, y_oof)

    # Fit ALL 10 learners on the full training window (needed for Table 5's
    # individual accuracy, even for the 2 that are excluded from the pool).
    fitted_models = {}
    for name, model in base_models.items():
        model_path = f"fitted_tscv_{name}.pkl"
        if os.path.exists(model_path):
            fitted_models[name] = joblib.load(model_path)
            print(name, "loaded fitted")
        else:
            fitted_models[name] = clone(model).fit(X_train, y_train_log)
            joblib.dump(fitted_models[name], model_path)
            print(name, "fitted on train window")

    model_order = list(STACK_POOL_KEYS)
    np.save("feature_order.npy", np.array(model_order))

    # Pool-only matrices feed the stacker and Table 6/7/8 (matches the
    # reference's P_cal/P_te, which are always built from `pool`, not `learners`).
    P_cal = np.column_stack([fitted_models[n].predict(X_cal) for n in model_order])
    P_te = np.column_stack([fitted_models[n].predict(X_valid) for n in model_order])
    test_meta = P_te
    np.save("test_meta.npy", test_meta)
    np.save("cal_meta.npy", P_cal)

    # All-10 matrices feed Table 5 (every individual learner's own accuracy,
    # matching the reference's `learners`-wide t5) and the legacy "all models"
    # comparison plot further below.
    P_cal_all = np.column_stack([fitted_models[n].predict(X_cal) for n in all_model_order])
    P_te_all = np.column_stack([fitted_models[n].predict(X_valid) for n in all_model_order])
    test_meta_all = P_te_all
    np.save("test_meta_all.npy", test_meta_all)
    np.save("cal_meta_all.npy", P_cal_all)

    stack_preds_cal = {
        "Stacking – simple average": P_cal.mean(axis=1),
        "Stacking – NNLS": P_cal @ nnls_w,
        "Stacking – Random Forest": meta_model.predict(P_cal),
    }
    stack_preds_te = {
        "Stacking – simple average": P_te.mean(axis=1),
        "Stacking – NNLS": P_te @ nnls_w,
        "Stacking – Random Forest": meta_model.predict(P_te),
    }

    sel = min(stack_preds_cal, key=lambda k: mean_squared_error(y_cal_log, stack_preds_cal[k]))
    print("Calibration RMSE by stacking variant:")
    for k, v in stack_preds_cal.items():
        print(f"  {k}: {math.sqrt(mean_squared_error(y_cal_log, v)):.5f}")
    print("Selected on calibration (before looking at test):", sel)
    print("Stacking pool (8 models, matches revision_analyses.py STACK_POOL):", model_order)
    print("NNLS weights:", dict(zip(model_order, np.round(nnls_w, 4))))

    final_pred = stack_preds_te[sel]
    # Keep the original variable names for the RF meta SHAP cells.
    final_pred_rf = stack_preds_te["Stacking – Random Forest"]

    r2_stacking = r2_score(y_valid_log, final_pred)
    mae_stacking = mean_absolute_error(y_valid_log, final_pred)
    rmse_stacking = np.sqrt(mean_squared_error(y_valid_log, final_pred))
    mape_stacking = mean_absolute_percentage_error(np.expm1(y_valid_log), np.expm1(final_pred))

    print("\n===== SELECTED STACKING ON CHRONOLOGICAL TEST =====")
    print(f"variant: {sel}")
    print(f"R2   : {r2_stacking:.5f}")
    print(f"MAE  : {mae_stacking:.5f}")
    print(f"RMSE : {rmse_stacking:.5f}")
    print(f"MAPE : {mape_stacking:.5f}")

    joblib.dump(meta_model, "meta_model.pkl")
    joblib.dump({"nnls_w": nnls_w, "selected": sel, "model_order": model_order}, "stacking_meta.pkl")
    np.save("meta_X.npy", meta_X)
    np.save("y_train_log.npy", np.asarray(y_train_log))
    np.save("final_pred.npy", final_pred)

    # Resume helper: rebuild test_meta from saved chronological fits if present.
    meta_model = joblib.load("meta_model.pkl")
    stacking_meta = joblib.load("stacking_meta.pkl") if os.path.exists("stacking_meta.pkl") else {}
    model_order = list(np.load("feature_order.npy"))  # 8-model stacking pool
    all_model_order = list(np.load("all_feature_order.npy")) if os.path.exists("all_feature_order.npy") else list(model_order)
    nnls_w = stacking_meta.get("nnls_w", None)

    base_models = {
        "xgb": final_xgb, "lgb": final_lgbm, "cat": final_cat, "gbr": final_gbr,
        "rf": final_rf, "knn": final_knn, "ann": final_ann,
        "ridge": final_ridge, "lasso": final_lasso, "enet": final_enet,
    }

    for name in all_model_order:
        mp = f"fitted_tscv_{name}.pkl"
        if not os.path.exists(mp):
            m = clone(base_models[name]).fit(X_train, y_train_log)
            joblib.dump(m, mp)
            del m
            gc.collect()
        print(f"{name}: fitted model available")

    if os.path.exists("test_meta.npy"):
        test_meta = np.load("test_meta.npy")
    else:
        cols = []
        for n in model_order:
            m = joblib.load(f"fitted_tscv_{n}.pkl")
            cols.append(m.predict(X_valid))
            del m
            gc.collect()
        test_meta = np.column_stack(cols)
        np.save("test_meta.npy", test_meta)

    if os.path.exists("test_meta_all.npy"):
        test_meta_all = np.load("test_meta_all.npy")
    else:
        cols = []
        for n in all_model_order:
            m = joblib.load(f"fitted_tscv_{n}.pkl")
            cols.append(m.predict(X_valid))
            del m
            gc.collect()
        test_meta_all = np.column_stack(cols)
        np.save("test_meta_all.npy", test_meta_all)

    if os.path.exists("final_pred.npy"):
        final_pred = np.load("final_pred.npy")
    elif nnls_w is not None and stacking_meta.get("selected") == "Stacking – NNLS":
        final_pred = test_meta @ nnls_w
    elif stacking_meta.get("selected") == "Stacking – simple average":
        final_pred = test_meta.mean(axis=1)
    else:
        final_pred = meta_model.predict(test_meta)

    r2_stacking = r2_score(y_valid_log, final_pred)
    mae_stacking = mean_absolute_error(y_valid_log, final_pred)
    rmse_stacking = np.sqrt(mean_squared_error(y_valid_log, final_pred))
    mape_stacking = mean_absolute_percentage_error(np.expm1(y_valid_log), np.expm1(final_pred))
    print(f"R2 {r2_stacking:.5f} | RMSE {rmse_stacking:.5f} | MAE {mae_stacking:.5f} | MAPE {mape_stacking:.5f}")

    meta_X = np.load("meta_X.npy")
    meta_model = joblib.load("meta_model.pkl")
    meta_feature_names = list(np.load("feature_order.npy"))

    # FINAL MEAN RESULTS OF ALL MODELS (for comparison & plots)
    display_names = {
        "xgb": "XGB", "lgb": "LGBM", "cat": "CAT", "gbr": "GBR", "ann": "ANN",
        "knn": "KNN", "ridge": "Ridge", "lasso": "Lasso", "enet": "ElasticNet", "rf": "RF",
    }

    results_with_stacking = {}
    for j, key in enumerate(all_model_order):
        preds = test_meta_all[:, j]
        results_with_stacking[display_names[key]] = {
            "R2":   r2_score(y_valid_log, preds),
            "RMSE": np.sqrt(mean_squared_error(y_valid_log, preds)),
            "MAE":  mean_absolute_error(y_valid_log, preds),
            "MAPE": mean_absolute_percentage_error(np.expm1(y_valid_log), np.expm1(preds))
        }
    results_with_stacking["Stacking"] = {
        "R2": r2_stacking, "RMSE": rmse_stacking, "MAE": mae_stacking, "MAPE": mape_stacking
    }

    # Convert to dataframe
    compare_df = pd.DataFrame(results_with_stacking).T

    # Sort by best R2 (descending)
    compare_df = compare_df.sort_values("R2", ascending=False)
    compare_df["MAPE"] = compare_df["MAPE"] * 100
    print(compare_df.round(4))

    from scipy.stats import wilcoxon

    # Two-sided Wilcoxon on chronological test absolute errors (log scale), Holm-adjusted.
    y_true = np.asarray(y_valid_log)
    abs_err = {"Stacking": np.abs(y_true - final_pred)}
    for j, key in enumerate(model_order):
        abs_err[display_names[key]] = np.abs(y_true - test_meta[:, j])

    rows = []
    raw_p = []
    for name, err in abs_err.items():
        if name == "Stacking":
            continue
        diff = err - abs_err["Stacking"]
        stat, pval = wilcoxon(err, abs_err["Stacking"], alternative="two-sided", zero_method="wilcox")
        rows.append({
            "Baseline": name,
            "Win rate (%)": 100.0 * np.mean(diff > 0),
            "Median error reduction": np.median(diff),
            "Wilcoxon statistic": stat,
            "p-value": pval,
        })
        raw_p.append(pval)

    sig_df = pd.DataFrame(rows)
    p = np.asarray(raw_p)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adjusted[idx] = min(running_max, 1.0)
    sig_df["p-value (Holm)"] = adjusted
    sig_df["Significant (alpha=0.05)"] = sig_df["p-value (Holm)"] < 0.05
    sig_df = sig_df.sort_values("p-value").reset_index(drop=True)
    sig_df.to_csv("stacking_significance_tests.csv", index=False)
    print(f"Chronological test transactions compared: {len(y_true):,}")
    print(sig_df.to_string(index=False))

    def metrics_full(y_log, yhat_log):
        P, Ph = np.expm1(y_log), np.expm1(yhat_log)
        ape = np.abs(Ph - P) / np.clip(P, 1e-12, None)
        r = Ph / np.clip(P, 1e-12, None)
        rt = np.median(r)
        return {
            "R2": r2_score(y_log, yhat_log),
            "RMSE": math.sqrt(mean_squared_error(y_log, yhat_log)),
            "MAE": mean_absolute_error(y_log, yhat_log),
            "MAPE (%)": 100 * ape.mean(),
            "MdAPE (%)": 100 * np.median(ape),
            "PE10 (%)": 100 * (ape <= 0.10).mean(),
            "PE20 (%)": 100 * (ape <= 0.20).mean(),
            "COD": 100 * np.abs(r - rt).mean() / rt,
            "PRD": r.mean() / (Ph.sum() / P.sum()),
        }


    def conformal_interval(y_cal, yhat_cal, rho_cal, yhat, rho, alpha):
        s = np.sort(np.abs(y_cal - yhat_cal) / np.clip(rho_cal, 1e-12, None))
        k = min(len(s), int(math.ceil((len(s) + 1) * (1 - alpha))))
        q = s[k - 1]
        return yhat - q * rho, yhat + q * rho


    def wilson_ci(k, n, z=1.959964):
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return 100 * (c - h), 100 * (c + h)


    def cluster_boot(diff, clusters, B=2000, seed=0):
        codes, inv = np.unique(clusters, return_inverse=True)
        S = np.bincount(inv, weights=diff)
        N = np.bincount(inv).astype(float)
        rng = np.random.default_rng(seed)
        G = len(codes)
        est = []
        for _ in range(B):
            w = np.bincount(rng.integers(0, G, G), minlength=G)
            est.append((w * S).sum() / max((w * N).sum(), 1e-12))
        est = np.array(est)
        naive_se = diff.std(ddof=1) / math.sqrt(len(diff))
        return {
            "mean": float(diff.mean()),
            "ci95": np.quantile(est, [0.025, 0.975]).tolist(),
            "ci90": np.quantile(est, [0.05, 0.95]).tolist(),
            "se_ratio": float(est.std(ddof=1) / naive_se) if naive_se > 0 else np.nan,
        }


    # --- Table 5-style chronological accuracy (ALL 10 learners, matching the
    # reference's `learners`-wide t5 -- not just the 8-model stacking pool).
    if "test_meta_all" not in globals():
        test_meta_all = np.load("test_meta_all.npy")
    if "all_model_order" not in globals():
        all_model_order = list(np.load("all_feature_order.npy"))
    pred_table = {}
    for j, key in enumerate(all_model_order):
        pred_table[display_names[key]] = metrics_full(y_valid_log, test_meta_all[:, j])
    if "stack_preds_te" in globals():
        for k, v in stack_preds_te.items():
            pred_table[k] = metrics_full(y_valid_log, v)
    else:
        pred_table["Stacking"] = metrics_full(y_valid_log, final_pred)

    t5 = pd.DataFrame(pred_table).T
    t5.to_csv("Table5_chronological_accuracy.csv")
    print("Chronological hold-out metrics (computed in this session):")
    display(t5.round(4))

    # --- Conformal intervals for each stacking variant + best single by MAPE
    rho_cal = P_cal.std(axis=1) + np.median(P_cal.std(axis=1)) if "P_cal" in globals() else None
    if rho_cal is None and os.path.exists("cal_meta.npy"):
        P_cal = np.load("cal_meta.npy")
        rho_cal = P_cal.std(axis=1) + np.median(P_cal.std(axis=1))
    P_te_loc = test_meta
    rho_te = P_te_loc.std(axis=1) + np.median(P_cal.std(axis=1))
    if "P_cal_all" not in globals():
        P_cal_all = np.load("cal_meta_all.npy")

    # Select on the CALIBRATION window (not the test set) to avoid selection leakage.
    _cal_rmse_single = {
        display_names[k]: math.sqrt(mean_squared_error(y_cal_log, P_cal_all[:, j]))
        for j, k in enumerate(all_model_order)
    }
    best_single = min(_cal_rmse_single, key=_cal_rmse_single.get)
    print("Best single learner on calibration RMSE:", best_single)

    ALPHAS = [0.20, 0.10, 0.05]
    MARGIN_MAPE = 0.5
    MARGIN_MAE = 0.005
    BOOT = 2000

    t6_rows = {}
    ints = {}
    candidates = {}
    if "stack_preds_te" in globals():
        candidates.update(stack_preds_te)
        cal_map = stack_preds_cal
    else:
        candidates["Stacking"] = final_pred
        cal_map = {"Stacking": meta_model.predict(P_cal)}

    # best_single is chosen among ALL 10 learners (t5 above), so it may fall
    # outside the 8-model stacking pool (e.g. Ridge/Lasso) -- look it up via the
    # all-10 matrices, not the pool-only P_cal/test_meta.
    name_to_col_all = {display_names[k]: j for j, k in enumerate(all_model_order)}
    if best_single in name_to_col_all:
        candidates[best_single] = test_meta_all[:, name_to_col_all[best_single]]
        cal_map[best_single] = P_cal_all[:, name_to_col_all[best_single]]

    for k, yh in candidates.items():
        yc = cal_map[k]
        row = {m: metrics_full(y_valid_log, yh)[m] for m in ["PE10 (%)", "PE20 (%)", "COD", "PRD"]}
        for al in ALPHAS:
            lo, hi = conformal_interval(np.asarray(y_cal_log), yc, rho_cal, yh, rho_te, al)
            row[f"Coverage {int(100*(1-al))}% (%)"] = 100 * ((np.asarray(y_valid_log) >= lo) & (np.asarray(y_valid_log) <= hi)).mean()
            # median relative width on the price scale
            row[f"Median width {int(100*(1-al))}% (%)"] = 100 * np.median(np.expm1(hi) / np.clip(np.expm1(yh), 1e-12, None) - np.expm1(lo) / np.clip(np.expm1(yh), 1e-12, None))
            ints[(k, al)] = (lo, hi)
        t6_rows[k] = row

    t6 = pd.DataFrame(t6_rows).T
    t6.to_csv("Table6_decision_level.csv")
    print("Decision-level metrics + conformal coverage:")
    display(t6.round(3))

    # --- Segments on the selected stacking variant
    seg_model = stacking_meta.get("selected") if os.path.exists("stacking_meta.pkl") else None
    if "sel" in globals():
        seg_model = sel
    if seg_model not in candidates:
        seg_model = list(candidates)[0]
    yh = candidates[seg_model]
    lo90, hi90 = ints[(seg_model, 0.10)]
    dte = X_valid.reset_index(drop=True)
    yte = np.asarray(y_valid_log)
    price = np.expm1(yte)
    segs = {}
    if "property_type_en" in dte.columns:
        for v in dte["property_type_en"].astype(str).unique():
            segs[f"Property type: {v}"] = dte["property_type_en"].astype(str) == v
    if "reg_type_en" in dte.columns:
        for v in dte["reg_type_en"].astype(str).unique():
            segs[f"Registration: {v}"] = dte["reg_type_en"].astype(str) == v
    qs = pd.qcut(price, 5, labels=False, duplicates="drop")
    for q in sorted(pd.unique(qs)):
        segs[f"Price quintile {int(q)+1}"] = qs == q
    if "year" in dte.columns:
        for yy in sorted(dte["year"].unique()):
            segs[f"Test year {yy}"] = dte["year"] == yy

    seg_rows = []
    for s, mask in segs.items():
        m = np.asarray(mask)
        if m.sum() < 10:
            continue
        mt = metrics_full(yte[m], yh[m])
        seg_rows.append({
            "Segment": s, "n": int(m.sum()),
            "MAPE (%)": mt["MAPE (%)"], "PE10 (%)": mt["PE10 (%)"], "COD": mt["COD"],
            "90% coverage (%)": 100 * ((yte[m] >= lo90[m]) & (yte[m] <= hi90[m])).mean(),
        })
    t7 = pd.DataFrame(seg_rows)
    t7.to_csv("Table7_segments.csv", index=False)
    display(t7.round(3))

    # --- Figure 6: monthly MAPE and 90% conformal coverage over the test
    # horizon, for the best single learner and the selected stacking variant
    # (matches revision_analyses.py's _plot_horizon exactly).
    _mon = pd.to_datetime(dte["instance_date"]).dt.to_period("M").astype(str).to_numpy()
    _fig6, _ax = plt.subplots(figsize=(7, 3.2))
    _ax2 = _ax.twinx()
    for _k, _col in [(best_single, "#1f77b4"), (seg_model, "#d62728")]:
        _yh_k = candidates[_k]
        _ape_k = np.abs(np.expm1(_yh_k) - price) / np.clip(price, 1e-12, None)
        _lo_k, _hi_k = ints[(_k, 0.10)]
        _cov_k = (yte >= _lo_k) & (yte <= _hi_k)
        _g = pd.DataFrame({"m": _mon, "ape": _ape_k, "cov": _cov_k}).groupby("m").mean()
        _ax.plot(_g.index, 100 * _g["ape"], color=_col, label=f"MAPE – {_k}")
        _ax2.plot(_g.index, 100 * _g["cov"], color=_col, ls="--", label=f"90% coverage – {_k}")
    _ax.set_ylabel("MAPE (%)")
    _ax2.set_ylabel("Coverage (%)")
    _ax2.axhline(90, color="grey", lw=0.8, ls=":")
    _ax.tick_params(axis="x", rotation=90, labelsize=6)
    _fig6.legend(fontsize=6, loc="upper left")
    _fig6.tight_layout()
    _fig6.savefig("Figure6_horizon.png", dpi=300)
    plt.show()
    plt.close(_fig6)

    # --- Triage rule for Section 4.2: share of chronological-test predictions
    # whose 90% conformal interval is narrow enough for automated decisioning,
    # and the accuracy among those auto-decidable predictions (evaluated, not
    # merely proposed -- matches revision_analyses.py's triage block).
    _triage = {}
    for _tol in [0.20, 0.30]:
        _width = np.expm1(hi90 - yh) - np.expm1(lo90 - yh)
        _auto = _width <= 2 * _tol
        _ape_all = np.abs(np.expm1(yh) - price) / np.clip(price, 1e-12, None)
        _triage[f"triage_tol_{int(100 * _tol)}"] = {
            "share_auto (%)": 100 * _auto.mean(),
            "within_tol_among_auto (%)": 100 * (_ape_all[_auto] <= _tol).mean() if _auto.any() else None,
        }
    print("Triage rule (share of predictions narrow enough to auto-decide, and accuracy among them):")
    print(json.dumps(_triage, indent=1))
    json.dump(_triage, open("triage_summary.json", "w"), indent=1)

    # --- TableS1: per-fold RMSE for every individually fitted learner, reusing
    # the per-fold cross_validate results already computed in each "final_*"
    # cell (no fresh computation, so this can never drift from Table 5/6).
    _fold_rmses = {
        "XGB": rmse_final_xgb, "LGBM": rmse_final_lgbm, "CAT": rmse_final_cat, "GBR": rmse_final_gbr,
        "ANN": rmse_final_ann, "KNN": rmse_final_knn, "Ridge": rmse_final_ridge, "Lasso": rmse_final_lasso,
        "ElasticNet": rmse_final_enet, "RF": rmse_final_rf,
    }
    _s1_rows = [{"Learner": _name, **{f"Fold {i + 1} RMSE": e for i, e in enumerate(_errs)}}
                for _name, _errs in _fold_rmses.items()]
    pd.DataFrame(_s1_rows).to_csv("TableS1_per_fold.csv", index=False)

    # --- Clustered bootstrap + TOST vs selected stacking
    clusters = X_valid["building_name_en"].astype(str).to_numpy() if "building_name_en" in X_valid.columns else np.arange(len(y_valid_log)).astype(str)
    e_ens = np.abs(yte - yh)
    P = np.expm1(yte)
    ape_ens = np.abs(np.expm1(yh) - P) / np.clip(P, 1e-12, None)
    cmp_rows, ps = [], []
    for j, key in enumerate(model_order):
        pb = test_meta[:, j]
        e_b = np.abs(yte - pb)
        d = e_b - e_ens
        nz = d[d != 0]
        rk = scipy_stats.rankdata(np.abs(nz))
        tp, tm = rk[nz > 0].sum(), rk[nz < 0].sum()
        pval = scipy_stats.wilcoxon(e_b, e_ens, alternative="two-sided", zero_method="wilcox").pvalue
        wins = int((e_ens < e_b).sum())
        lo, hi = wilson_ci(wins, len(yte))
        ape_b = np.abs(np.expm1(pb) - P) / np.clip(P, 1e-12, None)
        cb_mape = cluster_boot(100 * (ape_b - ape_ens), clusters, BOOT)
        cb_mae = cluster_boot(d, clusters, BOOT)
        cmp_rows.append({
            "Comparator": display_names[key],
            "Win rate (%)": 100 * wins / len(yte),
            "Win CI low": lo, "Win CI high": hi,
            "Median d|e|": np.median(d),
            "r_rb": (tp - tm) / (tp + tm) if (tp + tm) else np.nan,
            "dMAPE pp": cb_mape["mean"], "dMAPE CI95": cb_mape["ci95"], "dMAPE CI90": cb_mape["ci90"],
            "dMAE": cb_mae["mean"], "dMAE CI95": cb_mae["ci95"], "dMAE CI90": cb_mae["ci90"],
            "Equivalent MAPE (TOST)": (-MARGIN_MAPE < cb_mape["ci90"][0]) and (cb_mape["ci90"][1] < MARGIN_MAPE),
            "Equivalent MAE (TOST)": (-MARGIN_MAE < cb_mae["ci90"][0]) and (cb_mae["ci90"][1] < MARGIN_MAE),
            "Cluster SE / naive SE": cb_mape["se_ratio"],
            "p (two-sided)": pval,
        })
        ps.append(pval)

    def holm(pvals):
        p = np.asarray(pvals)
        o = np.argsort(p)
        mlen = len(p)
        adj = np.empty(mlen)
        run = 0.0
        for i, idx in enumerate(o):
            run = max(run, (mlen - i) * p[idx])
            adj[idx] = min(1.0, run)
        return adj

    t8 = pd.DataFrame(cmp_rows)
    t8["Holm p"] = holm(ps)
    t8.to_csv("Table8_statistics.csv", index=False)
    print(f"Compared against: {seg_model}")
    display(t8)

    # --- Table 10: cost-benefit of the 8-model stacking pool vs optimizing a
    # single Random Forest alone (Reviewer 2, comment 2.2). Counts are computed
    # from the ACTUAL budgets/folds already used above (HPO_BUDGET, HPO_FOLDS,
    # STACK_POOL_KEYS, C["STACK_FOLDS"]=5 OOF folds) -- not reviewer placeholder
    # numbers. Wall-clock times are measured by actually fitting RF alone and
    # the pool once more here, timed, on the real training data.
    _HPO_BUDGET_T10 = {"XGBoost": (15, 20), "LightGBM": (15, 20), "CatBoost": (10, 15), "GBR": (10, 15),
                       "Random Forest": (10, 15), "KNN": (10, 15), "ANN": (12, 15),
                       "Ridge": (8, 10), "Lasso": (8, 10), "ElasticNet": (8, 10)}
    _HPO_FOLDS_T10 = {k: (5 if k in ("Ridge", "Lasso", "ElasticNet") else 3) for k in _HPO_BUDGET_T10}
    _key_to_hpo_name = {"xgb": "XGBoost", "lgb": "LightGBM", "cat": "CatBoost", "gbr": "GBR",
                        "rf": "Random Forest", "knn": "KNN", "ann": "ANN",
                        "ridge": "Ridge", "lasso": "Lasso", "enet": "ElasticNet"}
    OOF_FOLDS = 5  # matches build_oof_meta_features(n_splits=5) above

    n_eval_rf = _HPO_BUDGET_T10["Random Forest"][0] * _HPO_BUDGET_T10["Random Forest"][1]
    n_fits_rf = n_eval_rf * _HPO_FOLDS_T10["Random Forest"]
    n_finalfits_rf = 1
    n_maintain_rf = 1

    n_eval_stack = sum(
        _HPO_BUDGET_T10[_key_to_hpo_name[k]][0] * _HPO_BUDGET_T10[_key_to_hpo_name[k]][1] for k in model_order
    )
    n_fits_stack = sum(
        _HPO_BUDGET_T10[_key_to_hpo_name[k]][0] * _HPO_BUDGET_T10[_key_to_hpo_name[k]][1] * _HPO_FOLDS_T10[_key_to_hpo_name[k]]
        for k in model_order
    )
    n_finalfits_stack = len(model_order) * (1 + OOF_FOLDS) + 1  # 1 full fit + 5 OOF folds per pool model, + 1 meta-learner
    n_maintain_stack = len(model_order) + 1  # 8 base learners + 1 meta-learner

    # Wall-clock: one timed fit of RF alone, and one timed fit cycle of the pool
    # (each pool model fit once) + the meta-learner, on the real training data.
    # clone(), not the shared global `preprocessor`, so this never mutates it.
    _t0 = time.time()
    clone(base_models["rf"]).fit(X_train, y_train_log)
    time_fit_rf = time.time() - _t0

    _t0 = time.time()
    _pool_preds_for_timing = []
    for _k in model_order:
        _m = clone(base_models[_k]).fit(X_train, y_train_log)
        _pool_preds_for_timing.append(_m.predict(X_train))
        del _m
        gc.collect()
    _P_timing = np.column_stack(_pool_preds_for_timing)
    RandomForestRegressor(n_estimators=500, max_depth=None, min_samples_leaf=50, max_features=1.0,
                          n_jobs=-1, random_state=0).fit(_P_timing, np.asarray(y_train_log))
    time_fit_stack = time.time() - _t0

    # Accuracy deltas on the chronological test, stacking vs the CMA-ES-tuned RF alone.
    _rf_test = pred_table[display_names["rf"]]
    delta_r2 = r2_stacking - _rf_test["R2"]
    delta_mae_pct = 100 * (mae_stacking - _rf_test["MAE"]) / abs(_rf_test["MAE"])
    delta_mape_pp = mape_stacking * 100 - _rf_test["MAPE (%)"]

    table10 = pd.DataFrame([
        {"Quantity": "Candidate evaluations during optimization", "Random Forest alone": n_eval_rf, "Stacking pool (8 models)": n_eval_stack},
        {"Quantity": "Model fits during optimization", "Random Forest alone": n_fits_rf, "Stacking pool (8 models)": n_fits_stack},
        {"Quantity": "Fits to train the final model", "Random Forest alone": n_finalfits_rf, "Stacking pool (8 models)": n_finalfits_stack},
        {"Quantity": "Fitted models to maintain", "Random Forest alone": n_maintain_rf, "Stacking pool (8 models)": n_maintain_stack},
        {"Quantity": "Wall-clock time to fit once (s)", "Random Forest alone": time_fit_rf, "Stacking pool (8 models)": time_fit_stack},
        {"Quantity": "Chronological test R2", "Random Forest alone": _rf_test["R2"], "Stacking pool (8 models)": r2_stacking},
        {"Quantity": "Chronological test MAE", "Random Forest alone": _rf_test["MAE"], "Stacking pool (8 models)": mae_stacking},
        {"Quantity": "Chronological test MAPE (%)", "Random Forest alone": _rf_test["MAPE (%)"], "Stacking pool (8 models)": mape_stacking * 100},
    ])
    table10["Ratio (stack / RF alone)"] = table10["Stacking pool (8 models)"] / table10["Random Forest alone"].replace(0, np.nan)
    table10.to_csv("Table10_cost_benefit.csv", index=False)
    print(f"Table 10 -- stacking vs Random Forest alone: dR2={delta_r2:+.4f}, dMAE={delta_mae_pct:+.2f}%, dMAPE={delta_mape_pp:+.2f}pp")
    display(table10)

    # --- Table S5: stacking with the ORIGINAL 10-learner pool (all fitted
    # learners, including Ridge and Lasso), for comparison with the 8-model pool
    # chosen above (Reviewer 1, comment 1.5(d): "results for the original
    # ten-learner pool are given in Supplementary Table S5").
    S5_OOF_CACHE = "meta_X_all10_tscv.npy"
    if os.path.exists(S5_OOF_CACHE):
        meta_X_all10 = np.load(S5_OOF_CACHE)
    else:
        meta_X_all10, _ = build_oof_meta_features(base_models, X_train, y_train_log, n_splits=5)
        np.save(S5_OOF_CACHE, meta_X_all10)

    oof_ok_10 = ~np.isnan(meta_X_all10).any(axis=1)
    y_oof_10 = np.asarray(y_train_log)[oof_ok_10]
    P_oof_10 = meta_X_all10[oof_ok_10]
    nnls_w_10, _ = nnls(P_oof_10, y_oof_10)
    meta_model_10 = RandomForestRegressor(
        n_estimators=500, max_depth=None, min_samples_leaf=50, max_features=1.0,
        n_jobs=-1, random_state=0,
    ).fit(P_oof_10, y_oof_10)

    P_cal_10 = np.column_stack([fitted_models[n].predict(X_cal) for n in all_model_order])
    P_te_10 = test_meta_all
    stack_preds_cal_10 = {
        "Stacking (10-model) – simple average": P_cal_10.mean(axis=1),
        "Stacking (10-model) – NNLS": P_cal_10 @ nnls_w_10,
        "Stacking (10-model) – Random Forest": meta_model_10.predict(P_cal_10),
    }
    stack_preds_te_10 = {
        "Stacking (10-model) – simple average": P_te_10.mean(axis=1),
        "Stacking (10-model) – NNLS": P_te_10 @ nnls_w_10,
        "Stacking (10-model) – Random Forest": meta_model_10.predict(P_te_10),
    }
    sel_10 = min(stack_preds_cal_10, key=lambda k: mean_squared_error(y_cal_log, stack_preds_cal_10[k]))
    final_pred_10 = stack_preds_te_10[sel_10]
    print("Selected 10-model stacking variant (by calibration RMSE):", sel_10)

    tableS5 = pd.DataFrame({k: metrics_full(y_valid_log, v) for k, v in stack_preds_te_10.items()}).T
    tableS5.loc["Stacking (8-model pool, chosen)"] = metrics_full(y_valid_log, final_pred)
    tableS5.to_csv("TableS5_ten_vs_eight_model_pool.csv")
    print("Table S5 -- 10-model pool stacking vs the chosen 8-model pool (chronological test):")
    display(tableS5.round(4))



    # SHAP settings: SHAP_PROFILES / SHAP_PROFILE near the top of this file ("small", "fast" or "paper").
    if RUN_SHAP:
        run_shap_section(fitted_models, model_order, nnls_w, meta_model, X_valid, X_train,
                         categorical_cols, numerical_cols, SHAP_PROFILE)
    else:
        print("SHAP section skipped (RUN_SHAP = False): Tables 11, 11b and 12 not recomputed.")
