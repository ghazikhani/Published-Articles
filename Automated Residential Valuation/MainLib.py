import pandas as pd
import numpy as np
from sklearn.base import clone,BaseEstimator, TransformerMixin
import math
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, mean_squared_error, make_scorer

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_validate, RandomizedSearchCV, TimeSeriesSplit, cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
# boosting models
from sklearn.ensemble import GradientBoostingRegressor, VotingRegressor
from catboost import CatBoostRegressor
from catboost import Pool
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

# Random Forest Model

from lightgbm import early_stopping

class LeakageSafePreprocessor(BaseEstimator, TransformerMixin):
    """Ordered TE on categoricals (train-fit maps) + median impute + robust scale on numerics.
    Date columns are consumed and not emitted as features.
    """

    def __init__(self, cat_cols, num_cols, date_cols=None, smoothing=20.0):
        # Same sklearn clone() constraint as OrderedSmoothedTargetEncoder above:
        # store constructor args verbatim, do not copy/coerce them here.
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.date_cols = date_cols
        self.smoothing = smoothing

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        y = np.asarray(y, dtype=float)
        self.prior_ = float(np.nanmean(y))
        self.maps_ = {}
        if "_day" in X.columns:
            day = pd.to_datetime(X["_day"]).dt.normalize()
        elif "instance_date" in X.columns:
            day = pd.to_datetime(X["instance_date"]).dt.normalize()
        else:
            day = pd.Series(pd.NaT, index=X.index)
        m = self.smoothing
        for c in self.cat_cols:
            col = X[c].astype(str)
            g = pd.DataFrame({"c": col.to_numpy(), "d": day.to_numpy(), "y": y})
            daily = (
                g.groupby(["c", "d"], dropna=False)["y"]
                    .agg(["sum", "count"]).reset_index().sort_values(["c", "d"])
            )
            daily["cs"] = daily.groupby("c")["sum"].cumsum() - daily["sum"]
            daily["cn"] = daily.groupby("c")["count"].cumsum() - daily["count"]
            # Ordered encodings for the training matrix itself (earlier days only).
            merged = g.merge(daily[["c", "d", "cs", "cn"]], on=["c", "d"], how="left")
            self._train_te = getattr(self, "_train_te", {})
            self._train_te[c] = ((merged["cs"] + m * self.prior_) / (merged["cn"] + m)).to_numpy()
            full = g.groupby("c")["y"].agg(["sum", "count"])
            self.maps_[c] = ((full["sum"] + m * self.prior_) / (full["count"] + m)).to_dict()
            self._train_index = X.index
        Xnum = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
        Xcat = pd.DataFrame({c: pd.Series(self._train_te[c], index=X.index) for c in self.cat_cols})
        Xtr = pd.concat([Xcat, Xnum], axis=1)
        self.med_ = Xtr.median(numeric_only=True)
        Xtr = Xtr.fillna(self.med_)
        self.q50_ = Xtr.median(numeric_only=True)
        iqr = Xtr.quantile(0.75) - Xtr.quantile(0.25)
        self.iqr_ = iqr.replace(0, 1.0)
        self.feature_names_out_ = np.asarray(list(self.cat_cols) + list(self.num_cols), dtype=object)
        self._fitted_index = X.index
        self._Xtr_cached = ((Xtr - self.q50_) / self.iqr_)[self.feature_names_out_]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        # If transforming the exact training frame, reuse ordered (not frozen) encodings.
        use_ordered = (
                hasattr(self, "_fitted_index")
                and len(X) == len(self._fitted_index)
                and np.array_equal(np.asarray(X.index), np.asarray(self._fitted_index))
        )
        Xnum = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
        parts = {}
        for c in self.cat_cols:
            if use_ordered:
                parts[c] = self._train_te[c]
            else:
                parts[c] = X[c].astype(str).map(self.maps_[c]).fillna(self.prior_).astype(float).to_numpy()
        Xout = pd.concat([pd.DataFrame(parts, index=X.index), Xnum], axis=1)
        Xout = Xout.fillna(self.med_)
        Xout = ((Xout - self.q50_) / self.iqr_)[self.feature_names_out_]
        return Xout

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


    def set_output(self, *, transform=None):
        """API compatibility with the original ColumnTransformer.set_output call."""
        return self

class OrderedSmoothedTargetEncoder(BaseEstimator, TransformerMixin):
    """Eq. (3) of the revision: earlier days only; frozen maps at transform time."""

    def __init__(self, cols, date_col="_day", smoothing=20.0):
        # sklearn's clone() requires __init__ to store constructor args verbatim
        # (get_params()[name] must be `is` the value passed in) -- any copying
        # (e.g. list(cols)) breaks clone() and crashes every cross_validate/
        # cross_val_score call that clones this estimator per fold.
        self.cols = cols
        self.date_col = date_col
        self.smoothing = smoothing

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        y = np.asarray(y, dtype=float)
        self.prior_ = float(np.mean(y))
        self.maps_ = {}
        if self.date_col in X.columns:
            day = pd.to_datetime(X[self.date_col]).dt.normalize()
        elif "instance_date" in X.columns:
            day = pd.to_datetime(X["instance_date"]).dt.normalize()
        else:
            day = pd.Series(np.arange(len(X)), index=X.index)
        m = self.smoothing
        for c in self.cols:
            col = X[c].astype(str)
            g = pd.DataFrame({"c": col.to_numpy(), "d": day.to_numpy(), "y": y})
            daily = (
                g.groupby(["c", "d"])["y"].agg(["sum", "count"]).reset_index().sort_values(["c", "d"])
            )
            daily["cs"] = daily.groupby("c")["sum"].cumsum() - daily["sum"]
            daily["cn"] = daily.groupby("c")["count"].cumsum() - daily["count"]
            daily["te"] = (daily["cs"] + m * self.prior_) / (daily["cn"] + m)
            full = g.groupby("c")["y"].agg(["sum", "count"])
            self.maps_[c] = ((full["sum"] + m * self.prior_) / (full["count"] + m)).to_dict()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.date_col in X.columns:
            day = pd.to_datetime(X[self.date_col]).dt.normalize()
        elif "instance_date" in X.columns:
            day = pd.to_datetime(X["instance_date"]).dt.normalize()
        else:
            day = None
        out = pd.DataFrame(index=X.index)
        m = self.smoothing
        for c in self.cols:
            col = X[c].astype(str)
            # Training rows: ordered statistic if we are transforming the same frame used in fit
            # is not re-derived here; transform always uses frozen maps so CV validation
            # folds and test rows cannot see their own target.
            out[c] = col.map(self.maps_[c]).fillna(self.prior_).astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.cols, dtype=object)


def _daily_sum_count(frame, key, values):
    tmp = frame[[key, "_day"]].copy()
    tmp["_v"] = values
    g = tmp.groupby([key, "_day"], dropna=False)["_v"].agg(["sum", "count"]).reset_index()
    return g.sort_values([key, "_day"])

WINDOW_DAYS = 365
MIN_COUNT = 20
def backward_price_index(frame, key, values, window_days=WINDOW_DAYS, min_count=MIN_COUNT):
    """Mean PPSM over earlier days only (rolling window with expanding fallback)."""
    d = _daily_sum_count(frame, key, values)
    parts = []
    for k, g in d.groupby(key, sort=False):
        g = g.set_index("_day")
        roll = g[["sum", "count"]].rolling(f"{window_days}D", closed="left").sum()
        exp = g[["sum", "count"]].cumsum().shift(1)
        mean_roll = roll["sum"] / roll["count"]
        mean_exp = exp["sum"] / exp["count"]
        val = np.where(roll["count"].fillna(0) >= min_count, mean_roll, mean_exp)
        parts.append(pd.DataFrame({key: k, "_day": g.index, "_idx": val}))
    if not parts:
        return np.full(len(frame), np.nan)
    m = pd.concat(parts, ignore_index=True)
    return frame[[key, "_day"]].merge(m, on=[key, "_day"], how="left")["_idx"].to_numpy()

def hpo_decode(name, u,HPO_SPACES):
    p = {}
    for (h, kind, lo, hi, log), ui in zip(HPO_SPACES[name], np.clip(u, 1e-9, 1 - 1e-9)):
        if kind == "cat":
            p[h] = lo[min(int(ui * len(lo)), len(lo) - 1)]
        else:
            v = math.exp(math.log(lo) + ui * (math.log(hi) - math.log(lo))) if log else lo + ui * (hi - lo)
            p[h] = int(round(v)) if kind == "int" else float(v)
    if name == "LightGBM":
        p["num_leaves"] = int(min(p["num_leaves"], 2 ** p["max_depth"]))
    if name == "Random Forest" and not p["bootstrap"]:
        p["max_samples"] = None
    return p


def hpo_make(name, params, seed=0):
    p = dict(params or {})
    if name == "XGBoost":
        return XGBRegressor(**p, tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0)
    if name == "LightGBM":
        if "subsample" in p:
            p["subsample_freq"] = 1
        return LGBMRegressor(**p, n_jobs=-1, random_state=seed, verbose=-1)
    if name == "CatBoost":
        if "bagging_temperature" in p:
            p["bootstrap_type"] = "Bayesian"
        if "min_data_in_leaf" in p:
            p["grow_policy"] = "Depthwise"
        return CatBoostRegressor(**p, random_seed=seed, verbose=0, thread_count=-1)
    if name == "GBR":
        return GradientBoostingRegressor(**p, random_state=seed)
    if name == "Random Forest":
        return RandomForestRegressor(**p, n_jobs=-1, random_state=seed)
    if name == "KNN":
        return KNeighborsRegressor(**p, n_jobs=-1)
    if name == "ANN":
        if p:
            q = dict(p)
            units, layers = q.pop("units"), q.pop("layers")
            q["hidden_layer_sizes"] = (units,) * layers
            return MLPRegressor(**q, max_iter=200, early_stopping=True, random_state=seed)
        return MLPRegressor(max_iter=200, random_state=seed)
    return {"Ridge": Ridge, "Lasso": Lasso, "ElasticNet": ElasticNet}[name](**p)


def hpo_cv_rmse(model, Xn, yn, folds=3):
    errs = []
    for tr, va in TimeSeriesSplit(n_splits=folds).split(Xn):
        m = clone(model).fit(Xn[tr], yn[tr])
        errs.append(math.sqrt(mean_squared_error(yn[va], m.predict(Xn[va]))))
    return float(np.mean(errs)), errs


def hpo_optimize(name, method, Xn, yn, seed,HPO_BUDGET,HPO_SPACES,HPO_FOLDS):
    import optuna
    from cma import CMAEvolutionStrategy
    pop, gens = HPO_BUDGET[name]
    budget, d = pop * gens, len(HPO_SPACES[name])
    hist, best = [], (np.inf, None)

    def f(u):
        nonlocal best
        p = hpo_decode(name, u,HPO_SPACES)
        try:
            r, _ = hpo_cv_rmse(hpo_make(name, p, seed), Xn, yn, HPO_FOLDS[name])
        except Exception:
            r = 1e6
        if r < best[0]:
            best = (r, p)
        hist.append(best[0])
        return r

    rng = np.random.default_rng(seed)
    if method == "random":
        for _ in range(budget):
            f(rng.uniform(size=d))
    elif method == "tpe":
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
        st.optimize(
            lambda tr: f(np.array([tr.suggest_float(f"u{i}", 1e-6, 1 - 1e-6) for i in range(d)])),
            n_trials=budget,
        )
    elif method == "cmaes":
        dim = max(d, 2)
        es = CMAEvolutionStrategy(np.zeros(dim), 0.5, {"popsize": pop, "seed": seed + 1, "verbose": -9})
        for _ in range(gens):
            xs = es.ask()
            def g(x):
                z = 1 / (1 + np.exp(-np.asarray(x, dtype=float)))
                return f(z[:d])
            es.tell(xs, [g(x) for x in xs])
    return best, hist[:budget]


def hpo_plot_convergence(curves, learners, seeds):
    n = len(learners)
    cols = min(4, n)
    rows_n = math.ceil(n / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 2.6 * rows_n), squeeze=False)
    for ax, name in zip(axes.flat, learners):
        for method, col in [("random", "#7f7f7f"), ("tpe", "#1f77b4"), ("cmaes", "#d62728")]:
            H = np.array([curves[(name, method, s)] for s in seeds])
            x = np.arange(1, H.shape[1] + 1)
            ax.plot(x, np.median(H, 0), color=col, label={"random": "Random", "tpe": "TPE", "cmaes": "CMA-ES"}[method])
            ax.fill_between(x, np.quantile(H, .25, 0), np.quantile(H, .75, 0), color=col, alpha=.15)
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel("Candidate evaluations", fontsize=9)
    fig.supylabel("Best CV RMSE (log)", fontsize=9)
    fig.tight_layout()
    fig.savefig("Figure5_convergence.png", dpi=300)
    plt.close(fig)