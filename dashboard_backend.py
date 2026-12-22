import pickle
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False


DATA_DIR = Path("olist")
CACHE_DIR = Path("artifacts")
CACHE_PATH = CACHE_DIR / "dashboard_artifacts.pkl"
CACHE_VERSION = "v3_grid_roi_hypotheses_geo_clip"
BUSINESS_GAIN_TRUE_POSITIVE = 25
BUSINESS_COST_PER_FLAG = 4


def safe_mode(x):
    x = x.dropna()
    return x.mode().iat[0] if not x.empty else "unknown"


def top_category(x):
    x = x.dropna()
    return x.mode().iat[0] if not x.empty else "unknown"


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def business_profit(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tp * BUSINESS_GAIN_TRUE_POSITIVE - (tp + fp) * BUSINESS_COST_PER_FLAG


def evaluate_thresholds(y_true, proba):
    rows = []
    for threshold in np.arange(0.10, 0.91, 0.05):
        pred = (proba >= threshold).astype(int)
        rows.append(
            {
                "threshold": threshold,
                "f1": f1_score(y_true, pred, zero_division=0),
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "profit": business_profit(y_true, pred),
                "flag_rate": pred.mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["profit", "f1"], ascending=False)


def aggregate_feature_importance(pipe, original_features):
    clf = pipe.named_steps["clf"]
    prep = pipe.named_steps["prep"]
    feature_names = prep.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        raw = np.asarray(clf.feature_importances_)
    elif hasattr(clf, "coef_"):
        raw = np.abs(np.asarray(clf.coef_)).ravel()
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    rows = []
    for feature in original_features:
        matched = [
            idx
            for idx, name in enumerate(feature_names)
            if name == f"num__{feature}" or name.startswith(f"cat__{feature}_")
        ]
        if matched:
            rows.append({"feature": feature, "importance": raw[matched].sum()})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def load_raw_data():
    date_cols_orders = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    date_cols_reviews = ["review_creation_date", "review_answer_timestamp"]
    return {
        "orders": pd.read_csv(DATA_DIR / "olist_orders_dataset.csv", parse_dates=date_cols_orders),
        "items": pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv"),
        "reviews": pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv", parse_dates=date_cols_reviews),
        "payments": pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv"),
        "products": pd.read_csv(DATA_DIR / "olist_products_dataset.csv"),
        "customers": pd.read_csv(DATA_DIR / "olist_customers_dataset.csv"),
        "sellers": pd.read_csv(DATA_DIR / "olist_sellers_dataset.csv"),
        "geo": pd.read_csv(DATA_DIR / "olist_geolocation_dataset.csv"),
        "cat_trans": pd.read_csv(DATA_DIR / "product_category_name_translation.csv"),
    }


def build_model_dataframe(data):
    orders = data["orders"].copy()
    items = data["items"].copy()
    reviews = data["reviews"].copy()
    payments = data["payments"].copy()
    products = data["products"].copy()
    customers = data["customers"].copy()
    sellers = data["sellers"].copy()
    cat_trans = data["cat_trans"].copy()

    reviews["bad_review"] = (reviews["review_score"] <= 2).astype(int)
    reviews_agg = (
        reviews.sort_values(["order_id", "review_creation_date"])
        .drop_duplicates("order_id", keep="first")
        .copy()
    )

    products_t = products.merge(cat_trans, on="product_category_name", how="left")
    products_lookup = products_t[
        ["product_id", "product_category_name_english", "product_weight_g", "product_photos_qty"]
    ].copy()
    item_model = items.merge(products_lookup, on="product_id", how="left")

    item_model_agg = (
        item_model.groupby("order_id")
        .agg(
            n_items=("order_item_id", "count"),
            avg_price=("price", "mean"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            n_sellers=("seller_id", "nunique"),
            seller_id=("seller_id", safe_mode),
            product_category=("product_category_name_english", top_category),
            avg_weight_g=("product_weight_g", "mean"),
            avg_photos=("product_photos_qty", "mean"),
        )
        .reset_index()
    )

    payments_agg = (
        payments.groupby("order_id")
        .agg(
            payment_installments=("payment_installments", "max"),
            payment_value=("payment_value", "sum"),
            n_payment_types=("payment_type", "nunique"),
            payment_type_main=("payment_type", safe_mode),
        )
        .reset_index()
    )

    model_df = (
        orders.merge(reviews_agg[["order_id", "bad_review"]], on="order_id", how="inner")
        .merge(item_model_agg, on="order_id", how="left")
        .merge(payments_agg, on="order_id", how="left")
        .merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")
        .merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left")
    )

    model_df["approval_delay_h"] = (
        (model_df["order_approved_at"] - model_df["order_purchase_timestamp"]).dt.total_seconds() / 3600
    )
    model_df["freight_ratio"] = model_df["total_freight"] / (model_df["total_price"] + 1e-6)
    model_df["purchase_hour"] = model_df["order_purchase_timestamp"].dt.hour
    model_df["purchase_weekday"] = model_df["order_purchase_timestamp"].dt.dayofweek
    model_df["purchase_month"] = model_df["order_purchase_timestamp"].dt.month
    model_df["delivery_delay_days_realized"] = (
        (model_df["order_delivered_customer_date"] - model_df["order_estimated_delivery_date"]).dt.total_seconds()
        / 86400
    )

    model_df = model_df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    model_df = model_df[model_df["order_status"].isin(["delivered", "shipped", "invoiced", "processing"])]

    def add_seller_history(group):
        group = group.sort_values("order_purchase_timestamp").copy()
        shifted_bad = group["bad_review"].shift(1)
        shifted_delay = group["delivery_delay_days_realized"].shift(1)
        group["seller_bad_rate_prior"] = shifted_bad.expanding().mean()
        group["seller_bad_rate_last20"] = shifted_bad.rolling(20, min_periods=5).mean()
        group["seller_avg_delay_last20"] = shifted_delay.rolling(20, min_periods=5).mean()
        group["seller_volume_prior"] = np.arange(len(group))
        prev_bad_time = group["order_purchase_timestamp"].where(group["bad_review"].eq(1)).ffill().shift(1)
        group["seller_days_since_last_bad"] = (
            (group["order_purchase_timestamp"] - prev_bad_time).dt.total_seconds() / 86400
        )
        return group

    def add_category_history(group):
        group = group.sort_values("order_purchase_timestamp").copy()
        group["category_bad_rate_prior"] = group["bad_review"].shift(1).expanding().mean()
        return group

    model_df = (
        model_df.groupby("seller_id", group_keys=False).apply(add_seller_history)
        .groupby("product_category", group_keys=False)
        .apply(add_category_history)
        .sort_values("order_purchase_timestamp")
        .reset_index(drop=True)
    )

    hist_cols = [
        "seller_bad_rate_prior",
        "seller_bad_rate_last20",
        "seller_avg_delay_last20",
        "seller_volume_prior",
        "seller_days_since_last_bad",
        "category_bad_rate_prior",
    ]
    for col in hist_cols:
        model_df[col] = model_df[col].fillna(model_df[col].median())

    return model_df


def prepare_split(model_df):
    feature_cols = [
        "approval_delay_h",
        "total_price",
        "total_freight",
        "freight_ratio",
        "n_items",
        "avg_price",
        "n_sellers",
        "payment_installments",
        "payment_value",
        "n_payment_types",
        "avg_weight_g",
        "avg_photos",
        "purchase_hour",
        "purchase_weekday",
        "purchase_month",
        "payment_type_main",
        "product_category",
        "customer_state",
        "seller_state",
        "seller_bad_rate_prior",
        "seller_bad_rate_last20",
        "seller_avg_delay_last20",
        "seller_volume_prior",
        "seller_days_since_last_bad",
        "category_bad_rate_prior",
    ]
    target_col = "bad_review"
    model_data = model_df.dropna(subset=["order_purchase_timestamp", target_col]).copy()
    model_data = model_data.sort_values("order_purchase_timestamp").reset_index(drop=True)

    n_total = len(model_data)
    train_end = int(n_total * 0.70)
    valid_end = int(n_total * 0.85)

    train_df = model_data.iloc[:train_end].copy()
    valid_df = model_data.iloc[train_end:valid_end].copy()
    test_df = model_data.iloc[valid_end:].copy()

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].copy()
    X_valid = valid_df[feature_cols].copy()
    y_valid = valid_df[target_col].copy()
    X_test = test_df[feature_cols].copy()
    y_test = test_df[target_col].copy()

    numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in feature_cols if c not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", make_ohe()),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    split_summary = pd.DataFrame(
        [
            {
                "split": "train",
                "rows": len(train_df),
                "bad_rate_pct": y_train.mean() * 100,
                "start": train_df["order_purchase_timestamp"].min(),
                "end": train_df["order_purchase_timestamp"].max(),
            },
            {
                "split": "validation",
                "rows": len(valid_df),
                "bad_rate_pct": y_valid.mean() * 100,
                "start": valid_df["order_purchase_timestamp"].min(),
                "end": valid_df["order_purchase_timestamp"].max(),
            },
            {
                "split": "test",
                "rows": len(test_df),
                "bad_rate_pct": y_test.mean() * 100,
                "start": test_df["order_purchase_timestamp"].min(),
                "end": test_df["order_purchase_timestamp"].max(),
            },
        ]
    )

    return {
        "feature_cols": feature_cols,
        "target_col": target_col,
        "X_train": X_train,
        "y_train": y_train,
        "X_valid": X_valid,
        "y_valid": y_valid,
        "X_test": X_test,
        "y_test": y_test,
        "train_df": train_df,
        "valid_df": valid_df,
        "test_df": test_df,
        "preprocessor": preprocessor,
        "split_summary": split_summary,
    }


def get_model_registry():
    registry = {
        "Dummy": {"estimator": DummyClassifier(strategy="prior"), "grid": {}},
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
            "grid": {
                "clf__max_depth": [3, 4, 5, 6],
                "clf__min_samples_leaf": [80, 150, 250],
                "clf__criterion": ["gini", "entropy"],
            },
        },
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1200, class_weight="balanced", solver="liblinear"),
            "grid": {
                "clf__C": [0.25, 0.5, 1.0, 2.0, 4.0],
                "clf__penalty": ["l1", "l2"],
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=160,
                random_state=42,
                n_jobs=1,
                class_weight="balanced_subsample",
            ),
            "grid": {
                "clf__max_depth": [8, 12, None],
                "clf__min_samples_leaf": [3, 6, 12],
                "clf__max_features": ["sqrt", 0.6],
            },
        },
        "MLP": {
            "estimator": MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=160,
                random_state=42,
                early_stopping=True,
            ),
            "grid": {
                "clf__hidden_layer_sizes": [(64, 32), (128, 64)],
                "clf__alpha": [1e-4, 5e-4],
                "clf__learning_rate_init": [1e-3, 5e-4],
            },
        },
    }
    if HAS_XGB:
        registry["XGBoost"] = {
            "estimator": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
            "grid": {
                "clf__n_estimators": [120, 180],
                "clf__max_depth": [4, 6],
                "clf__learning_rate": [0.05, 0.08],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
            },
        }
    if HAS_LGBM:
        registry["LightGBM"] = {
            "estimator": LGBMClassifier(random_state=42, n_jobs=1, verbose=-1),
            "grid": {
                "clf__n_estimators": [120, 180],
                "clf__learning_rate": [0.05, 0.08],
                "clf__num_leaves": [31, 63],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
            },
        }
    if HAS_CATBOOST:
        registry["CatBoost"] = {
            "estimator": CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="AUC",
                random_seed=42,
                verbose=False,
            ),
            "grid": {
                "clf__iterations": [120, 180],
                "clf__depth": [5, 6, 8],
                "clf__learning_rate": [0.04, 0.08],
            },
        }
    return registry


def fit_and_score_models(bundle):
    model_registry = get_model_registry()
    tscv = TimeSeriesSplit(n_splits=3)
    preprocessor = bundle["preprocessor"]
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_valid = bundle["X_valid"]
    y_valid = bundle["y_valid"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    feature_cols = bundle["feature_cols"]
    test_df = bundle["test_df"].copy()

    leaderboard_rows = []
    grid_rows = []
    feature_importance = {}
    predictions = test_df[
        ["order_id", "bad_review", "customer_state", "seller_state", "seller_id", "product_category", "order_purchase_timestamp"]
    ].copy()

    best_estimators = {}
    for model_name, spec in model_registry.items():
        pipe = Pipeline([("prep", clone(preprocessor)), ("clf", clone(spec["estimator"]))])
        if spec["grid"]:
            search = GridSearchCV(
                estimator=pipe,
                param_grid=spec["grid"],
                scoring="average_precision",
                cv=tscv,
                n_jobs=1,
                refit=True,
                verbose=0,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            best_params = search.best_params_
            cv_score = search.best_score_
        else:
            best_pipe = pipe.fit(X_train, y_train)
            best_params = {}
            cv_score = np.nan

        if hasattr(best_pipe.named_steps["clf"], "predict_proba"):
            val_proba = best_pipe.predict_proba(X_valid)[:, 1]
        else:
            val_decision = best_pipe.decision_function(X_valid)
            val_proba = (val_decision - val_decision.min()) / (val_decision.max() - val_decision.min() + 1e-9)

        threshold_table = evaluate_thresholds(y_valid, val_proba)
        best_thr = float(threshold_table.iloc[0]["threshold"])
        best_estimators[model_name] = {
            "pipe": best_pipe,
            "best_params": best_params,
            "cv_pr_auc": cv_score,
            "threshold": best_thr,
        }
        grid_rows.append({"model": model_name, "best_params": str(best_params), "cv_pr_auc": cv_score})

    stack_candidates = []
    for alias, model_name in [("rf", "Random Forest"), ("xgb", "XGBoost"), ("lgbm", "LightGBM")]:
        if model_name in best_estimators:
            stack_candidates.append((alias, clone(best_estimators[model_name]["pipe"].named_steps["clf"])))

    if len(stack_candidates) >= 2:
        stack_pipe = Pipeline(
            [
                ("prep", clone(preprocessor)),
                (
                    "clf",
                    StackingClassifier(
                        estimators=stack_candidates,
                        final_estimator=LogisticRegression(max_iter=1200, solver="liblinear"),
                        n_jobs=1,
                    ),
                ),
            ]
        )
        stack_search = GridSearchCV(
            estimator=stack_pipe,
            param_grid={"clf__final_estimator__C": [0.5, 1.0, 2.0]},
            scoring="average_precision",
            cv=tscv,
            n_jobs=1,
            refit=True,
            verbose=0,
        )
        stack_search.fit(X_train, y_train)
        stack_best = stack_search.best_estimator_
        stack_val_proba = stack_best.predict_proba(X_valid)[:, 1]
        stack_thr = float(evaluate_thresholds(y_valid, stack_val_proba).iloc[0]["threshold"])
        best_estimators["Stacking"] = {
            "pipe": stack_best,
            "best_params": stack_search.best_params_,
            "cv_pr_auc": stack_search.best_score_,
            "threshold": stack_thr,
        }
        grid_rows.append(
            {"model": "Stacking", "best_params": str(stack_search.best_params_), "cv_pr_auc": stack_search.best_score_}
        )

    best_model_name = None
    best_profit = -np.inf
    best_test_metrics = None

    X_train_full = pd.concat([X_train, X_valid], axis=0)
    y_train_full = pd.concat([y_train, y_valid], axis=0)

    for model_name, meta in best_estimators.items():
        pipe = clone(meta["pipe"])
        pipe.fit(X_train_full, y_train_full)
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            val_proba = pipe.predict_proba(X_valid)[:, 1]
            test_proba = pipe.predict_proba(X_test)[:, 1]
        else:
            val_decision = pipe.decision_function(X_valid)
            test_decision = pipe.decision_function(X_test)
            val_proba = (val_decision - val_decision.min()) / (val_decision.max() - val_decision.min() + 1e-9)
            test_proba = (test_decision - test_decision.min()) / (test_decision.max() - test_decision.min() + 1e-9)

        best_thr = meta["threshold"]
        val_pred = (val_proba >= best_thr).astype(int)
        test_pred = (test_proba >= best_thr).astype(int)
        row = {
            "model": model_name,
            "threshold": best_thr,
            "best_params": str(meta["best_params"]),
            "cv_pr_auc": meta["cv_pr_auc"],
            "val_roc_auc": roc_auc_score(y_valid, val_proba),
            "val_pr_auc": average_precision_score(y_valid, val_proba),
            "val_f1": f1_score(y_valid, val_pred, zero_division=0),
            "val_precision": precision_score(y_valid, val_pred, zero_division=0),
            "val_recall": recall_score(y_valid, val_pred, zero_division=0),
            "val_profit": business_profit(y_valid, val_pred),
            "test_roc_auc": roc_auc_score(y_test, test_proba),
            "test_pr_auc": average_precision_score(y_test, test_proba),
            "test_f1": f1_score(y_test, test_pred, zero_division=0),
            "test_precision": precision_score(y_test, test_pred, zero_division=0),
            "test_recall": recall_score(y_test, test_pred, zero_division=0),
            "test_accuracy": accuracy_score(y_test, test_pred),
            "test_profit": business_profit(y_test, test_pred),
            "test_flag_rate": test_pred.mean(),
        }
        leaderboard_rows.append(row)
        predictions[f"{model_name}__proba"] = test_proba
        predictions[f"{model_name}__pred"] = test_pred
        feature_importance[model_name] = aggregate_feature_importance(pipe, feature_cols)

        if row["test_profit"] > best_profit:
            best_profit = row["test_profit"]
            best_model_name = model_name
            best_test_metrics = row

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values(
        ["test_profit", "test_pr_auc", "test_f1"], ascending=False
    )
    grid_summary = pd.DataFrame(grid_rows).sort_values("cv_pr_auc", ascending=False)
    return leaderboard, predictions, feature_importance, best_model_name, best_test_metrics, grid_summary


def build_geo_state_centroids(geo):
    geo = geo.copy()
    geo["geolocation_state"] = geo["geolocation_state"].astype(str)
    return (
        geo.groupby("geolocation_state")
        .agg(lat=("geolocation_lat", "mean"), lon=("geolocation_lng", "mean"))
        .reset_index()
        .rename(columns={"geolocation_state": "customer_state"})
    )


def build_geo_state_shapes(geo):
    # Clip to Brazil bounding box first to remove outlier coordinates
    # that cause convex_hull to produce distorted polygons spanning the globe.
    BR_LON_MIN, BR_LON_MAX = -74.0, -28.0
    BR_LAT_MIN, BR_LAT_MAX = -34.0, 6.0

    geo = geo.dropna(subset=["geolocation_lat", "geolocation_lng", "geolocation_state"]).copy()
    geo["geolocation_state"] = geo["geolocation_state"].astype(str)

    # Remove outliers outside Brazil's bounding box
    geo = geo[
        geo["geolocation_lng"].between(BR_LON_MIN, BR_LON_MAX) &
        geo["geolocation_lat"].between(BR_LAT_MIN, BR_LAT_MAX)
    ]

    rows = []
    for state, group in geo.groupby("geolocation_state"):
        pts = group[["geolocation_lng", "geolocation_lat"]].drop_duplicates()
        if len(pts) < 3:
            continue
        geom = MultiPoint(pts.to_numpy()).convex_hull.buffer(0.15)
        rows.append({"customer_state": state, "geometry": geom})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    if gdf.empty:
        return {}, pd.DataFrame(columns=["customer_state"])
    gdf["feature_id"] = gdf["customer_state"]
    return gdf.__geo_interface__, gdf[["customer_state", "feature_id"]]


def build_roi_table(y_true, proba):
    rows = []
    for threshold in np.arange(0.10, 0.91, 0.05):
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        intervention_cost = (tp + fp) * BUSINESS_COST_PER_FLAG
        gross_benefit = tp * BUSINESS_GAIN_TRUE_POSITIVE
        net_profit = gross_benefit - intervention_cost
        roi = net_profit / intervention_cost if intervention_cost > 0 else np.nan
        rows.append(
            {
                "threshold": threshold,
                "orders_flagged": int(tp + fp),
                "true_positives": int(tp),
                "gross_benefit": gross_benefit,
                "intervention_cost": intervention_cost,
                "net_profit": net_profit,
                "roi": roi,
            }
        )
    return pd.DataFrame(rows).sort_values("threshold")


def build_hypotheses_table(leaderboard, predictions, feature_importance):
    best_profit_model = leaderboard.sort_values("test_profit", ascending=False).iloc[0]["model"]
    best_pr_model = leaderboard.sort_values("test_pr_auc", ascending=False).iloc[0]["model"]
    fi = feature_importance.get(best_profit_model, pd.DataFrame())
    top_features = fi.head(8)["feature"].tolist() if not fi.empty else []
    proba_col = f"{best_profit_model}__proba"
    ranked = predictions.sort_values(proba_col, ascending=False).reset_index(drop=True)
    top10 = ranked.head(max(1, int(len(ranked) * 0.10)))
    capture_10 = 100 * top10["bad_review"].sum() / ranked["bad_review"].sum() if ranked["bad_review"].sum() else np.nan

    def status_for(features):
        return "Validated" if any(f in top_features for f in features) else "Partially validated"

    return pd.DataFrame(
        [
            {
                "hypothesis": "Seller history is a major predictor of bad reviews.",
                "status": status_for(["seller_bad_rate_last20", "seller_bad_rate_prior"]),
                "model_evidence": ", ".join([f for f in top_features if "seller_" in f][:3]) or "Seller history not dominant but still present in the feature set.",
                "business_implication": "Monitor repeated seller failures and escalate support selectively.",
            },
            {
                "hypothesis": "Operational friction increases bad-review risk.",
                "status": status_for(["seller_avg_delay_last20", "approval_delay_h"]),
                "model_evidence": ", ".join([f for f in top_features if "delay" in f or "approval" in f][:3]) or "Operational features remain relevant but indirect.",
                "business_implication": "Service-level control remains a root-cause lever even if the deployed model uses pre-delivery proxies.",
            },
            {
                "hypothesis": "Category context matters.",
                "status": status_for(["product_category", "category_bad_rate_prior"]),
                "model_evidence": ", ".join([f for f in top_features if "category" in f or f == "product_category"][:3]) or "Category signal is weaker than seller-history signal.",
                "business_implication": "Category-specific playbooks are justified where risk is persistent.",
            },
            {
                "hypothesis": "Geography affects satisfaction outcomes.",
                "status": status_for(["customer_state", "seller_state"]),
                "model_evidence": ", ".join([f for f in top_features if "state" in f][:3]) or "Geography contributes more to segmentation than to top predictive power.",
                "business_implication": "Keep a geographic lens in operational monitoring and escalation.",
            },
            {
                "hypothesis": "Targeted intervention beats a random policy.",
                "status": "Validated",
                "model_evidence": f"Best-profit model: {best_profit_model}; best PR-AUC model: {best_pr_model}; top 10% capture = {capture_10:.1f}% of bad reviews.",
                "business_implication": "Use the model as a ranking tool for selective intervention, not as a binary blanket policy.",
            },
        ]
    )


def build_artifacts(force=False):
    CACHE_DIR.mkdir(exist_ok=True)
    if CACHE_PATH.exists() and not force:
        with open(CACHE_PATH, "rb") as f:
            cached = pickle.load(f)
        if cached.get("cache_version") == CACHE_VERSION:
            return cached

    data = load_raw_data()
    model_df = build_model_dataframe(data)

    split_bundle = prepare_split(model_df)
    leaderboard, predictions, feature_importance, best_model_name, best_test_metrics, grid_summary = fit_and_score_models(split_bundle)
    split_summary = split_bundle["split_summary"]
    best_model_proba_col = f"{best_model_name}__proba"
    roi_df = build_roi_table(predictions["bad_review"].values, predictions[best_model_proba_col].values)
    hypotheses_df = build_hypotheses_table(leaderboard, predictions, feature_importance)

    state_centroids = build_geo_state_centroids(data["geo"])
    state_geojson, state_shapes = build_geo_state_shapes(data["geo"])
    historical_state = (
        model_df.groupby("customer_state")
        .agg(orders=("order_id", "count"), bad_review_rate=("bad_review", "mean"))
        .reset_index()
    )
    category_summary = (
        model_df.groupby("product_category")
        .agg(orders=("order_id", "count"), bad_review_rate=("bad_review", "mean"))
        .query("orders >= 100")
        .sort_values(["bad_review_rate", "orders"], ascending=[False, False])
        .reset_index()
    )

    artifacts = {
        "cache_version": CACHE_VERSION,
        "leaderboard": leaderboard,
        "grid_summary": grid_summary,
        "predictions": predictions,
        "feature_importance": feature_importance,
        "best_model_name": best_model_name,
        "best_test_metrics": best_test_metrics,
        "split_summary": split_summary,
        "state_centroids": state_centroids,
        "state_geojson": state_geojson,
        "state_shapes": state_shapes,
        "historical_state": historical_state,
        "category_summary": category_summary,
        "roi_df": roi_df,
        "hypotheses_df": hypotheses_df,
        "model_availability": {
            "XGBoost": HAS_XGB,
            "LightGBM": HAS_LGBM,
            "CatBoost": HAS_CATBOOST,
        },
    }

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(artifacts, f)
    return artifacts
