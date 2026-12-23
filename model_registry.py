"""Candidate models and grids shared by the notebook and the dashboard.

The grids lean towards small, regularised models: the signal at approval is weak and
larger models only fit noise in the training period.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

SEED = 42


def _sklearn_models():
    return {
        "Dummy": {"estimator": DummyClassifier(strategy="prior"), "grid": {}},
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
            "grid": {
                "clf__max_depth": [3, 4, 5],
                "clf__min_samples_leaf": [80, 250, 500],
                "clf__criterion": ["gini", "entropy"],
            },
        },
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1200, class_weight="balanced", solver="liblinear"),
            "grid": {"clf__C": [0.01, 0.05, 0.25, 1.0], "clf__penalty": ["l1", "l2"]},
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=160, random_state=SEED, n_jobs=1, class_weight="balanced_subsample"
            ),
            "grid": {"clf__max_depth": [4, 6, 8], "clf__min_samples_leaf": [12, 50]},
        },
        "MLP": {
            "estimator": MLPClassifier(max_iter=160, random_state=SEED, early_stopping=True),
            "grid": {
                "clf__hidden_layer_sizes": [(32,), (64, 32)],
                "clf__alpha": [5e-4, 1e-2],
            },
        },
    }


def _boosting_models():
    models = {}
    if HAS_XGB:
        models["XGBoost"] = {
            "estimator": XGBClassifier(
                eval_metric="logloss", random_state=SEED, n_jobs=1, subsample=0.8, colsample_bytree=0.8
            ),
            "grid": {
                "clf__n_estimators": [60, 120],
                "clf__max_depth": [2, 3, 4],
                "clf__learning_rate": [0.03, 0.05],
                "clf__min_child_weight": [1, 20],
            },
        }
    if HAS_LGBM:
        models["LightGBM"] = {
            "estimator": LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, colsample_bytree=0.8),
            "grid": {
                "clf__n_estimators": [60, 120],
                "clf__num_leaves": [7, 15, 31],
                "clf__learning_rate": [0.03, 0.05],
                "clf__min_child_samples": [20, 100],
            },
        }
    if HAS_CATBOOST:
        models["CatBoost"] = {
            "estimator": CatBoostClassifier(
                loss_function="Logloss",
                random_seed=SEED,
                verbose=False,
                thread_count=1,
                allow_writing_files=False,
            ),
            "grid": {
                "clf__iterations": [60, 120],
                "clf__depth": [3, 4, 5],
                "clf__learning_rate": [0.04, 0.08],
            },
        }
    return models


def get_model_registry():
    return {**_sklearn_models(), **_boosting_models()}
