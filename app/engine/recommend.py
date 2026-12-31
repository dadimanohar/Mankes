"""Algorithm suggestions: a quick cross-validated benchmark on a sample, or rules where a benchmark
is not meaningful (reinforcement learning). Results are a shortlist, not a final verdict."""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

from .profiling import is_text
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAX_ROWS = 15000


def _matrix(df: pd.DataFrame, target) -> tuple[pd.DataFrame, pd.Series | None]:
    """Numeric feature matrix for benchmarking, even if the user skipped some preparation."""
    X = df.drop(columns=[target]) if target in df.columns else df
    cols = {}
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_bool_dtype(s):
            cols[c] = s.astype(float)
        elif pd.api.types.is_numeric_dtype(s):
            cols[c] = s.astype("float64")
        elif pd.api.types.is_datetime64_any_dtype(s):
            cols[c] = s.astype("int64").astype("float64") / 8.64e13
        else:
            cols[c] = pd.Series(pd.factorize(s.astype(object))[0], index=s.index).astype("float64")
    M = pd.DataFrame(cols, index=X.index).replace([np.inf, -np.inf], np.nan)
    M = M.dropna(axis=1, how="all")
    M = M.fillna(M.median())
    y = df[target] if target in df.columns else None
    return M, y


def _sub(M, y, n=MAX_ROWS):
    if len(M) > n:
        idx = M.sample(n, random_state=0).index
        M, y = M.loc[idx], (y.loc[idx] if y is not None else None)
    return M, y


def _supervised(M, y, kind, models, progress):
    ok = y.notna()
    M, y = M[ok], y[ok]
    if kind == "regression":
        cv, scoring = KFold(3, shuffle=True, random_state=0), {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
        yv = y.astype("float64")
    else:
        yv = pd.Series(pd.factorize(y)[0], index=y.index)
        if yv.nunique() < 2:
            return []
        smallest = int(yv.value_counts().min())
        cv = StratifiedKFold(max(2, min(3, smallest)), shuffle=True, random_state=0)
        scoring = {"bacc": "balanced_accuracy", "f1": "f1_macro"}
    out = []
    for i, (label, key, est) in enumerate(models):
        if progress:
            progress(0.1 + 0.8 * i / len(models), f"Testing {label}")
        t0 = time.time()
        try:
            r = cross_validate(est, M, yv, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        except Exception as e:  # noqa: BLE001 - a failing candidate must not stop the others
            out.append({"name": label, "key": key, "metric": "failed", "score": float("-inf"), "extra": str(e)[:80]})
            continue
        if kind == "regression":
            sc = float(np.mean(r["test_r2"]))
            out.append({"name": label, "key": key, "metric": "R²", "score": sc,
                        "extra": f"RMSE {-np.mean(r['test_rmse']):.4g}", "seconds": time.time() - t0})
        else:
            sc = float(np.mean(r["test_bacc"]))
            out.append({"name": label, "key": key, "metric": "Balanced accuracy", "score": sc,
                        "extra": f"F1 {np.mean(r['test_f1']):.3f}", "seconds": time.time() - t0})
    return out


def _models(kind, task):
    from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                                  RandomForestClassifier, RandomForestRegressor)
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    if kind == "regression":
        m = [("Linear / Ridge Regression", "ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
             ("Random Forest", "rf", RandomForestRegressor(n_estimators=120, n_jobs=-1, random_state=0)),
             ("Gradient Boosting", "hgb", HistGradientBoostingRegressor(random_state=0)),
             ("K-Nearest Neighbours", "knn", make_pipeline(StandardScaler(), KNeighborsRegressor()))]
        mlp = ("Neural network (MLP)", "mlp", TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=0)),
            transformer=StandardScaler()))
    else:
        m = [("Logistic Regression", "logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
             ("Random Forest", "rf", RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=0,
                                                            class_weight="balanced")),
             ("Gradient Boosting", "hgb", HistGradientBoostingClassifier(random_state=0)),
             ("K-Nearest Neighbours", "knn", make_pipeline(StandardScaler(), KNeighborsClassifier()))]
        mlp = ("Neural network (MLP)", "mlp", make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=0)))
    if task == "Deep Learning":
        return [mlp] + [x for x in m if x[1] in ("hgb", "rf")]
    return m + ([mlp] if task in ("Regression", "Classification") else [])


def _clustering(M, progress):
    from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import NearestNeighbors
    X = StandardScaler().fit_transform(M.to_numpy())
    Xs = X[np.random.RandomState(0).choice(len(X), min(len(X), 4000), replace=False)]

    def sil(lbl, data):
        u = set(lbl) - {-1}
        if len(u) < 2 or len(set(lbl)) > len(data) - 1:
            return float("-inf")
        mask = lbl != -1
        return float(silhouette_score(data[mask], lbl[mask]))
    out = []
    for i, (name, fit) in enumerate([
            ("K-Means", lambda k: KMeans(k, n_init=5, random_state=0).fit_predict(Xs)),
            ("Gaussian Mixture", lambda k: GaussianMixture(k, random_state=0).fit_predict(Xs)),
            ("Agglomerative (Ward)", lambda k: AgglomerativeClustering(k).fit_predict(Xs[:2500]))]):
        if progress:
            progress(0.15 + 0.2 * i, f"Testing {name}")
        best = (float("-inf"), 0)
        for k in range(2, 9):
            data_lbl = fit(k)
            data = Xs[:2500] if name.startswith("Agglo") else Xs
            sc = sil(np.asarray(data_lbl), data)
            if sc > best[0]:
                best = (sc, k)
        out.append({"name": name, "key": name, "metric": "Silhouette", "score": best[0],
                    "extra": f"best k = {best[1]}"})
    if progress:
        progress(0.8, "Testing DBSCAN")
    nn = NearestNeighbors(n_neighbors=5).fit(Xs)
    eps = float(np.percentile(nn.kneighbors(Xs)[0][:, -1], 90))
    lbl = DBSCAN(eps=max(eps, 1e-6), min_samples=5).fit_predict(Xs)
    n_cl, noise = len(set(lbl) - {-1}), float(np.mean(lbl == -1))
    out.append({"name": "DBSCAN", "key": "dbscan", "metric": "Silhouette", "score": sil(lbl, Xs),
                "extra": f"{n_cl} clusters, {100 * noise:.0f}% noise"})
    return out


def _dim_reduction(M, progress):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE, trustworthiness
    X = StandardScaler().fit_transform(M.to_numpy())
    pca = PCA().fit(X)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    Xs = X[np.random.RandomState(0).choice(len(X), min(len(X), 1500), replace=False)]
    if progress:
        progress(0.5, "Testing 2-D projections")
    t_pca = float(trustworthiness(Xs, PCA(2).fit_transform(Xs), n_neighbors=10))
    out = [{"name": "PCA", "key": "pca", "metric": "Trustworthiness (2-D)", "score": t_pca,
            "extra": f"{n90} components keep 90% of variance, {n95} keep 95% (of {X.shape[1]})"}]
    if X.shape[1] >= 3 and len(Xs) >= 50:
        z = TSNE(2, perplexity=min(30, len(Xs) // 4), random_state=0, init="pca").fit_transform(Xs)
        out.append({"name": "t-SNE / UMAP (visualisation)", "key": "tsne", "metric": "Trustworthiness (2-D)",
                    "score": float(trustworthiness(Xs, z, n_neighbors=10)),
                    "extra": "good for plots, not for downstream modelling"})
    return out


def _rl(df, target):
    names = {c.lower(): c for c in df.columns}

    def find(pat):
        return [orig for low, orig in names.items() if re.search(pat, low)]
    roles = {"reward": find(r"reward|^rew$|^r$"), "action": find(r"action|^act$|^a$"),
             "done": find(r"done|terminal|terminated|truncated"), "next state": find(r"next|^s_?prime|^s2")}
    missing = [k for k, v in roles.items() if not v]
    discrete = None
    if roles["action"]:
        a = df[roles["action"][0]]
        discrete = (not pd.api.types.is_float_dtype(a)) or a.nunique() <= 20
    recs = []
    if discrete is True:
        recs += [("DQN / Double DQN", "discrete action space"), ("PPO", "stable on-policy default"),
                 ("CQL / IQL", "if the data is a fixed log (offline RL)")]
    elif discrete is False:
        recs += [("SAC", "continuous actions, sample efficient"), ("TD3", "continuous actions"),
                 ("CQL / IQL", "if the data is a fixed log (offline RL)")]
    else:
        recs += [("PPO", "works for both action types; confirm the action column first")]
    out = [{"name": n, "key": n, "metric": "Rule-based", "score": float("nan"), "extra": why} for n, why in recs]
    return out, roles, missing


def _tfidf(df, text_col, target, kind, progress):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.naive_bayes import ComplementNB
    from sklearn.svm import LinearSVC
    d = df[[text_col, target]].dropna()
    d = d.sample(min(len(d), 10000), random_state=0)
    X, y = d[text_col].astype(str), d[target]
    if kind == "regression":
        cands = [("TF-IDF + Ridge", Ridge())]
        scoring, cv, metric = {"s": "r2"}, KFold(3, shuffle=True, random_state=0), "R²"
        yv = y.astype("float64")
    else:
        cands = [("TF-IDF + Logistic Regression", LogisticRegression(max_iter=500)),
                 ("TF-IDF + Linear SVM", LinearSVC()), ("TF-IDF + Complement Naive Bayes", ComplementNB())]
        yv = pd.Series(pd.factorize(y)[0], index=y.index)
        smallest = int(yv.value_counts().min()) if yv.nunique() > 1 else 0
        if smallest < 2:
            return []
        scoring, cv, metric = {"s": "balanced_accuracy"}, StratifiedKFold(min(3, smallest), shuffle=True, random_state=0), "Balanced accuracy"
    out = []
    for i, (name, est) in enumerate(cands):
        if progress:
            progress(0.2 + 0.2 * i, f"Testing {name}")
        pipe = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2 if len(d) > 100 else 1,
                                             max_features=20000, ngram_range=(1, 2)), est)
        r = cross_validate(pipe, X, yv, cv=cv, scoring=scoring)
        out.append({"name": name, "key": name, "metric": metric, "score": float(np.mean(r["test_s"])), "extra": ""})
    return out


def run_benchmark(df_ready: pd.DataFrame, df_clean: pd.DataFrame, ctx: dict, progress=None) -> dict:
    """Returns {"results": [...], "best": name|None, "notes": [...], "caveat": str}."""
    task, target, kind = ctx["task"], ctx.get("target"), ctx["kind"]
    notes, results = [], []
    M, y = _matrix(df_ready, target)
    if M.shape[1] == 0:
        return {"results": [], "best": None, "notes": ["No usable feature columns."], "caveat": ""}
    if progress:
        progress(0.05, "Preparing sample")

    if task == "Reinforcement Learning":
        results, roles, missing = _rl(df_ready, target)
        for k, v in roles.items():
            notes.append(f"{k}: {', '.join(v) if v else 'not found'}")
        if missing:
            notes.append("Missing roles: " + ", ".join(missing) + ". Offline RL needs state, action, reward, next state and done.")
    elif task == "Clustering":
        Ms, _ = _sub(M, None, 20000)
        results = _clustering(Ms, progress)
    elif task == "Dimensionality Reduction":
        Ms, _ = _sub(M, None, 20000)
        results = _dim_reduction(Ms, progress)
    elif task == "NLP":
        texts = [c for c in df_clean.columns if c != target and is_text(df_clean[c])
                 and df_clean[c].dropna().astype(str).str.len().mean() > 20]
        if not texts or target not in df_clean.columns:
            notes.append("No free-text column or no target found; NLP benchmark skipped.")
        else:
            results = _tfidf(df_clean, texts[0], target, kind, progress)
            notes.append(f"Text column used: {texts[0]}")
    else:
        Ms, ys = _sub(M, y)
        results = _supervised(Ms, ys, kind, _models(kind, task), progress)
        if task == "Deep Learning":
            notes.append("Gradient boosting often matches or beats neural networks on tabular data; "
                         "use deep learning when you have lots of data or non-tabular inputs.")

    scored = [r for r in results if np.isfinite(r["score"])]
    scored.sort(key=lambda r: -r["score"])
    rest = [r for r in results if not np.isfinite(r["score"])]
    results = scored + rest
    best = scored[0]["name"] if scored else (results[0]["name"] if results else None)
    if progress:
        progress(1.0, "Done")
    return {"results": results, "best": best, "notes": notes,
            "caveat": f"Estimated with 3-fold cross-validation on up to {MAX_ROWS:,} rows and default settings. "
                      "Treat it as a shortlist and tune the winner."}
