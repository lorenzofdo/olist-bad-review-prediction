import numpy as np
import pandas as pd
import pytest

from features import (
    HISTORY_COLS,
    add_history_features,
    calendar_delay_days,
    history_as_of,
    purge_unlabelled,
    purged_time_series_splits,
)

T = pd.Timestamp


def make_orders(rows):
    """rows: (approved, answered, bad, delivered, estimated) for one seller and category."""
    df = pd.DataFrame(rows, columns=["approved", "answered", "bad_review", "delivered", "estimated"])
    return pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(len(df))],
            "seller_id": "s1",
            "product_category": "toys",
            "order_purchase_timestamp": pd.to_datetime(df["approved"]),
            "order_approved_at": pd.to_datetime(df["approved"]),
            "review_answer_timestamp": pd.to_datetime(df["answered"]),
            "order_delivered_customer_date": pd.to_datetime(df["delivered"]),
            "order_estimated_delivery_date": pd.to_datetime(df["estimated"]),
            "bad_review": df["bad_review"],
        }
    )


def random_orders(n=400, seed=0):
    rng = np.random.default_rng(seed)
    approved = T("2018-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 100, n)), unit="D")
    delivered = approved + pd.to_timedelta(rng.uniform(2, 30, n), unit="D")
    return pd.DataFrame(
        {
            "order_id": np.arange(n).astype(str),
            "seller_id": rng.choice(["a", "b", "c"], n),
            "product_category": rng.choice(["x", "y"], n),
            "order_purchase_timestamp": approved,
            "order_approved_at": approved,
            "review_answer_timestamp": delivered + pd.to_timedelta(rng.uniform(0, 5, n), unit="D"),
            "order_delivered_customer_date": delivered,
            "order_estimated_delivery_date": approved.normalize() + pd.Timedelta(days=15),
            "bad_review": rng.integers(0, 2, n),
        }
    )


def test_delivery_on_the_promised_day_is_not_late():
    delivered = pd.Series([T("2018-01-10 21:30"), T("2018-01-11 00:05"), T("2018-01-08 10:00")])
    estimated = pd.Series([T("2018-01-10")] * 3)
    assert calendar_delay_days(delivered, estimated).tolist() == [0, 1, -2]


def test_review_answered_after_approval_is_ignored():
    df = make_orders(
        [
            ("2018-01-01", "2018-01-20", 1, "2018-01-15", "2018-01-10"),
            ("2018-01-05", "2018-01-25", 0, "2018-01-12", "2018-01-20"),
            ("2018-01-22", "2018-02-10", 0, "2018-02-01", "2018-02-05"),
        ]
    )
    out = add_history_features(df)
    assert np.isnan(out.loc[1, "seller_bad_rate_prior"])
    assert out.loc[2, "seller_bad_rate_prior"] == 1.0
    assert out.loc[2, "category_bad_rate_prior"] == 1.0
    assert out.loc[2, "seller_days_since_last_bad"] == pytest.approx(2.0)


def test_own_label_never_enters_own_history_even_with_corrupt_dates():
    df = make_orders([("2018-01-10", "2018-01-01", 1, "2018-01-02", "2018-01-05")])
    out = add_history_features(df)
    assert out[["seller_bad_rate_prior", "category_bad_rate_prior"]].isna().all().all()


def test_future_outcomes_do_not_change_past_features():
    df = random_orders()
    cutoff = T("2018-02-20")
    altered = df.copy()
    future_review = altered["review_answer_timestamp"] >= cutoff
    future_delivery = altered["order_delivered_customer_date"] >= cutoff
    altered.loc[future_review, "bad_review"] = 1 - altered.loc[future_review, "bad_review"]
    altered.loc[future_delivery, "order_delivered_customer_date"] += pd.Timedelta(days=40)
    past = df["order_approved_at"] <= cutoff
    before = add_history_features(df).loc[past, HISTORY_COLS]
    after = add_history_features(altered).loc[past, HISTORY_COLS]
    pd.testing.assert_frame_equal(before, after)


def test_history_matches_brute_force():
    df = random_orders()
    out = add_history_features(df)
    for i in range(0, len(df), 37):
        row = df.loc[i]
        known = df[(df.seller_id == row.seller_id) & (df.review_answer_timestamp < row.order_approved_at)]
        known = known.sort_values("review_answer_timestamp")
        expected = known.bad_review.mean() if len(known) else np.nan
        assert out.loc[i, "seller_bad_rate_prior"] == pytest.approx(expected, nan_ok=True)
        expected20 = known.bad_review.tail(20).mean() if len(known) >= 5 else np.nan
        assert out.loc[i, "seller_bad_rate_last20"] == pytest.approx(expected20, nan_ok=True)


def test_history_as_of_respects_min_periods():
    known = np.array([1, 2, 3], dtype="datetime64[D]")
    result = history_as_of(np.array([10], dtype="datetime64[D]"), known, np.ones(3), window=20, min_periods=5)
    assert np.isnan(result[0])


def test_input_frame_is_not_mutated():
    df = random_orders(50)
    snapshot = df.copy(deep=True)
    add_history_features(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_purge_drops_labels_unknown_at_cutoff():
    df = make_orders(
        [
            ("2018-01-01", "2018-01-05", 0, "2018-01-04", "2018-01-10"),
            ("2018-01-02", "2018-02-05", 1, "2018-02-01", "2018-01-10"),
        ]
    )
    assert purge_unlabelled(df, T("2018-01-20"))["order_id"].tolist() == ["o0"]


def test_cv_folds_only_train_on_labels_known_before_the_fold():
    df = random_orders()
    folds = purged_time_series_splits(df, n_splits=3)
    assert len(folds) == 3
    for train_idx, valid_idx in folds:
        start = df["order_approved_at"].iloc[valid_idx].min()
        assert len(train_idx) > 0
        assert (df["review_answer_timestamp"].iloc[train_idx] < start).all()
        assert set(train_idx).isdisjoint(valid_idx)
