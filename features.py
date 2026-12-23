"""Point-in-time features and splits shared by the notebook and the dashboard.

Every order is scored at approval. A past review only counts once the customer has
answered it, and a past delay only counts once that parcel has been delivered.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

RECENT_WINDOW = 20
RECENT_MIN_PERIODS = 5

HISTORY_COLS = [
    "seller_bad_rate_prior",
    "seller_bad_rate_last20",
    "seller_avg_delay_last20",
    "seller_volume_prior",
    "seller_days_since_last_bad",
    "category_bad_rate_prior",
]


def calendar_delay_days(delivered, estimated):
    """Whole calendar days after the promised date. Delivery on that day counts as 0."""
    return (delivered.dt.normalize() - estimated.dt.normalize()).dt.days


def decision_time(df):
    """Moment of scoring: approval, or purchase when the approval date is missing."""
    return df["order_approved_at"].fillna(df["order_purchase_timestamp"])


def history_as_of(query_times, known_at, values, window=None, min_periods=1):
    """Mean of the values already known strictly before each query time."""
    order = np.argsort(known_at, kind="stable")
    cumulative = np.concatenate([[0.0], np.cumsum(np.asarray(values, dtype=float)[order])])
    end = np.searchsorted(np.asarray(known_at)[order], query_times, side="left")
    start = np.zeros_like(end) if window is None else np.maximum(end - window, 0)
    count = end - start
    enough = count >= min_periods
    means = (cumulative[end] - cumulative[start]) / np.maximum(count, 1)
    return np.where(enough, means, np.nan)


def days_since_last(query_times, event_times):
    """Days since the last event known strictly before each query time."""
    result = np.full(len(query_times), np.nan)
    if len(event_times) == 0:
        return result
    events = np.sort(event_times)
    position = np.searchsorted(events, query_times, side="left") - 1
    found = position >= 0
    result[found] = (query_times[found] - events[position[found]]) / np.timedelta64(1, "D")
    return result


def _known_after_decision(event_time, decided):
    """Corrupt dates must not let an order see its own outcome."""
    return event_time.where(event_time.isna() | (event_time >= decided), decided)


def _seller_history(group):
    queries = group["_decided"].to_numpy()
    reviewed = group.dropna(subset=["_review_known"])
    delivered = group.dropna(subset=["_delivery_known", "_delay"])
    review_known, bad = reviewed["_review_known"].to_numpy(), reviewed["bad_review"].to_numpy()
    recent = {"window": RECENT_WINDOW, "min_periods": RECENT_MIN_PERIODS}
    return pd.DataFrame(
        {
            "seller_bad_rate_prior": history_as_of(queries, review_known, bad),
            "seller_bad_rate_last20": history_as_of(queries, review_known, bad, **recent),
            "seller_avg_delay_last20": history_as_of(
                queries, delivered["_delivery_known"].to_numpy(), delivered["_delay"].to_numpy(), **recent
            ),
            "seller_volume_prior": np.searchsorted(np.sort(queries), queries, side="left").astype(float),
            "seller_days_since_last_bad": days_since_last(queries, review_known[bad == 1]),
        },
        index=group.index,
    )


def _category_history(group):
    reviewed = group.dropna(subset=["_review_known"])
    rate = history_as_of(
        group["_decided"].to_numpy(), reviewed["_review_known"].to_numpy(), reviewed["bad_review"].to_numpy()
    )
    return pd.DataFrame({"category_bad_rate_prior": rate}, index=group.index)


def add_history_features(df):
    """Return a copy with seller and category history as known when each order was approved.

    Missing history stays as NaN: the model pipeline imputes it with training data only.
    """
    decided = decision_time(df)
    work = df.assign(
        _decided=decided,
        _review_known=_known_after_decision(df["review_answer_timestamp"], decided),
        _delivery_known=_known_after_decision(df["order_delivered_customer_date"], decided),
        _delay=calendar_delay_days(df["order_delivered_customer_date"], df["order_estimated_delivery_date"]),
    )
    seller = pd.concat([_seller_history(g) for _, g in work.groupby("seller_id")])
    category = pd.concat([_category_history(g) for _, g in work.groupby("product_category")])
    return df.join(seller).join(category)


def purge_unlabelled(df, cutoff):
    """Keep only the rows whose review had been answered before the cutoff."""
    return df[df["review_answer_timestamp"] < cutoff].copy()


def purged_time_series_splits(df, n_splits=3):
    """Expanding-window folds without training labels answered after the fold starts."""
    decided = decision_time(df).reset_index(drop=True)
    answered = df["review_answer_timestamp"].reset_index(drop=True)
    folds = []
    for train_idx, valid_idx in TimeSeriesSplit(n_splits=n_splits).split(df):
        known = (answered.iloc[train_idx] < decided.iloc[valid_idx].min()).to_numpy()
        folds.append((train_idx[known], valid_idx))
    return folds
