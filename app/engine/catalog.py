"""Tasks and algorithms: what each algorithm needs from the data.

The preparation planner reads these flags to decide how to convert text,
dates and categories, and whether to scale.
"""
from __future__ import annotations

from dataclasses import dataclass

AUTO = "Let the app decide"

TASKS = [
    "Regression",
    "Classification",
    "Clustering",
    "Dimensionality Reduction",
    "Reinforcement Learning",
    "Deep Learning",
    "NLP",
]

# Tasks that need a target column.
NEEDS_TARGET = {"Regression", "Classification", "Deep Learning", "NLP"}
# Tasks where a target is optional / not used.
NO_TARGET = {"Clustering", "Dimensionality Reduction"}


@dataclass(frozen=True)
class Algo:
    name: str
    task: str
    numeric_only: bool = True      # every feature must be numeric
    scale: str = "none"            # none | standard | minmax
    nan_ok: bool = False
    onehot_ok: bool = True         # one-hot is a sensible default for categories
    linear: bool = False           # sensitive to collinearity / skew
    text_mode: str = "tfidf"       # tfidf | keep (keep raw text, e.g. transformers)
    proxy: str = ""                # benchmark model key used to estimate it
    note: str = ""


def _a(name, task, **kw):
    return Algo(name=name, task=task, **kw)


ALGOS: list[Algo] = [
    # Regression
    _a("Linear / Ridge Regression", "Regression", scale="standard", linear=True, proxy="ridge",
       note="Numeric input only. Scaling and low collinearity help."),
    _a("Random Forest Regressor", "Regression", proxy="rf",
       note="Numeric input only. No scaling needed; robust to outliers."),
    _a("Gradient Boosting (XGBoost / LightGBM / sklearn)", "Regression", nan_ok=True, proxy="hgb",
       note="Numeric input. No scaling needed. Strong default for tables."),
    _a("K-Nearest Neighbours Regressor", "Regression", scale="standard", proxy="knn",
       note="Needs scaled numeric input; slow on very large data."),
    _a("Support Vector Regression", "Regression", scale="standard", proxy="knn",
       note="Needs scaled numeric input."),
    # Classification
    _a("Logistic Regression", "Classification", scale="standard", linear=True, proxy="logreg",
       note="Numeric input only. Scaling and low collinearity help."),
    _a("Random Forest Classifier", "Classification", proxy="rf",
       note="Numeric input only. No scaling needed."),
    _a("Gradient Boosting (XGBoost / LightGBM / sklearn)", "Classification", nan_ok=True, proxy="hgb",
       note="Numeric input. No scaling needed. Strong default for tables."),
    _a("Support Vector Machine", "Classification", scale="standard", proxy="knn",
       note="Needs scaled numeric input."),
    _a("K-Nearest Neighbours Classifier", "Classification", scale="standard", proxy="knn",
       note="Needs scaled numeric input."),
    _a("Naive Bayes", "Classification", scale="minmax", proxy="logreg",
       note="Works best with non-negative features."),
    # Clustering
    _a("K-Means", "Clustering", scale="standard", proxy="kmeans",
       note="Distance based: scale numeric features."),
    _a("DBSCAN", "Clustering", scale="standard", proxy="dbscan", note="Distance based: scale features."),
    _a("Agglomerative (Hierarchical)", "Clustering", scale="standard", proxy="agglo",
       note="Distance based: scale features; slow above ~20k rows."),
    _a("Gaussian Mixture", "Clustering", scale="standard", proxy="gmm", note="Scale numeric features."),
    # Dimensionality reduction
    _a("PCA", "Dimensionality Reduction", scale="standard", proxy="pca",
       note="Needs centred and scaled numeric features."),
    _a("t-SNE / UMAP (visualisation)", "Dimensionality Reduction", scale="standard", proxy="tsne",
       note="Scaled numeric features; for visualisation, not modelling."),
    # Reinforcement learning (logged / offline data)
    _a("DQN (discrete actions)", "Reinforcement Learning", scale="standard", proxy="rl",
       note="State columns numeric and scaled; needs action, reward, next state, done."),
    _a("PPO", "Reinforcement Learning", scale="standard", proxy="rl", note="Scaled numeric states."),
    _a("SAC / TD3 (continuous actions)", "Reinforcement Learning", scale="standard", proxy="rl",
       note="Scaled numeric states and actions."),
    _a("Offline RL (CQL / IQL)", "Reinforcement Learning", scale="standard", proxy="rl",
       note="Logged transitions: state, action, reward, next state, done."),
    # Deep learning on tabular data
    _a("MLP (PyTorch / Keras)", "Deep Learning", scale="standard", linear=True, proxy="mlp",
       note="Scaled numeric input; one-hot or embeddings for categories."),
    _a("TabNet / FT-Transformer", "Deep Learning", scale="standard", proxy="mlp",
       note="Scaled numeric input."),
    # NLP
    _a("TF-IDF + Linear model", "NLP", text_mode="tfidf", proxy="tfidf_lr",
       note="Text is vectorised; clean text column is kept as text for the vectoriser."),
    _a("Transformer fine-tuning (BERT family)", "NLP", numeric_only=False, text_mode="keep",
       proxy="tfidf_lr", note="Keeps raw text; only light cleaning is applied."),
]


def algos_for(task: str) -> list[Algo]:
    return [a for a in ALGOS if a.task == task]


def get_algo(task: str, name: str | None) -> Algo:
    """Return the chosen algorithm, or a neutral profile when the app decides."""
    if name and name != AUTO:
        for a in ALGOS:
            if a.task == task and a.name == name:
                return a
    text_mode = "keep" if task == "NLP" else "tfidf"
    return Algo(name=AUTO, task=task, numeric_only=(task != "NLP"), text_mode=text_mode, proxy="auto",
                note="Data is made fully numeric; scaling is applied inside the benchmark models.")


def target_kind(task: str, y) -> str:
    """'regression' or 'classification' (or 'none') for a task and target series."""
    import pandas as pd
    if task == "Regression":
        return "regression"
    if task == "Classification":
        return "classification"
    if task in NO_TARGET or task == "Reinforcement Learning" or y is None:
        return "none"
    s = pd.Series(y).dropna()
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 15:
        return "regression"
    return "classification"
