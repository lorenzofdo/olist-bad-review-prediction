import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard_backend import (
    BUSINESS_COST_PER_FLAG,
    BUSINESS_GAIN_TRUE_POSITIVE,
    build_artifacts,
)


st.set_page_config(
    page_title="Olist Business Decision Dashboard",
    page_icon="📦",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_artifacts():
    return build_artifacts(force=False)


def capture_at_pct(df, proba_col, pct):
    ranked = df.sort_values(proba_col, ascending=False).reset_index(drop=True)
    n = max(1, int(len(ranked) * pct))
    subset = ranked.head(n)
    total_bad = ranked["bad_review"].sum()
    captured = subset["bad_review"].sum()
    return {
        "orders_flagged": n,
        "bad_reviews_captured_pct": 100 * captured / total_bad if total_bad else 0.0,
        "bad_rate_in_segment_pct": 100 * subset["bad_review"].mean() if len(subset) else 0.0,
        "profit": captured * BUSINESS_GAIN_TRUE_POSITIVE - n * BUSINESS_COST_PER_FLAG,
    }


def seller_policy(df, proba_col, min_orders, top_n):
    seller_table = (
        df.groupby("seller_id")
        .agg(
            orders=("order_id", "count"),
            avg_risk=(proba_col, "mean"),
            actual_bad_rate=("bad_review", "mean"),
        )
        .query("orders >= @min_orders")
        .sort_values(["avg_risk", "orders"], ascending=[False, False])
    )
    chosen = seller_table.head(top_n).index
    flagged = df[df["seller_id"].isin(chosen)].copy()
    total_bad = df["bad_review"].sum()
    captured = flagged["bad_review"].sum()
    return seller_table, {
        "orders_flagged": len(flagged),
        "bad_reviews_captured_pct": 100 * captured / total_bad if total_bad else 0.0,
        "bad_rate_in_segment_pct": 100 * flagged["bad_review"].mean() if len(flagged) else 0.0,
        "profit": captured * BUSINESS_GAIN_TRUE_POSITIVE - len(flagged) * BUSINESS_COST_PER_FLAG,
    }


def expected_bad_reviews(df, risk_col):
    return df[risk_col].sum()


def format_pct(x):
    return f"{100 * x:.1f}%"


st.title("Olist Business Decision Dashboard")
st.caption(
    "Interactive view of model performance, geographic risk, and intervention policies for bad-review prevention."
)

with st.spinner("Loading data and cached model artifacts... first run may take a while."):
    artifacts = load_artifacts()

leaderboard = artifacts["leaderboard"].copy()
grid_summary = artifacts["grid_summary"].copy()
predictions = artifacts["predictions"].copy()
feature_importance = artifacts["feature_importance"]
historical_state = artifacts["historical_state"].copy()
state_centroids = artifacts["state_centroids"].copy()
state_geojson = artifacts["state_geojson"]
state_shapes = artifacts["state_shapes"].copy()
category_summary = artifacts["category_summary"].copy()
split_summary = artifacts["split_summary"].copy()
best_model_name = artifacts["best_model_name"]
availability = artifacts["model_availability"]
roi_df = artifacts["roi_df"].copy()
hypotheses_df = artifacts["hypotheses_df"].copy()
chosen_row = leaderboard.set_index("model", drop=False).loc[best_model_name]
best_pr_row = leaderboard.sort_values("test_pr_auc", ascending=False).iloc[0]
base_bad_rate = predictions["bad_review"].mean()
cap10_best = capture_at_pct(predictions, f"{best_model_name}__proba", 0.10)
expected_bad_total = expected_bad_reviews(predictions, f"{best_model_name}__proba")

st.sidebar.header("Controls")
model_name = st.sidebar.selectbox("Selected model", leaderboard["model"].tolist(), index=0)
decision_mode = st.sidebar.radio(
    "Decision policy",
    ["Top-risk orders", "High-risk sellers"],
)
top_pct = st.sidebar.slider("Flag top % of orders", 5, 50, 10, 5)
seller_min_orders = st.sidebar.slider("Minimum seller orders", 5, 50, 10, 5)
top_n_sellers = st.sidebar.slider("Top risky sellers", 5, 50, 15, 5)

proba_col = f"{model_name}__proba"
pred_col = f"{model_name}__pred"
selected_metrics = leaderboard.loc[leaderboard["model"] == model_name].iloc[0]

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["Overview", "Model Comparison", "Decision Simulator", "ROI", "Geography", "Hypotheses", "Sellers & Categories"]
)

with tab1:
    st.subheader("Executive Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model chosen on validation", best_model_name)
    c2.metric("Selected model test profit", f"{selected_metrics['test_profit']:.0f}")
    c3.metric("Selected model ROC-AUC", f"{selected_metrics['test_roc_auc']:.3f}")
    c4.metric("Selected model PR-AUC", f"{selected_metrics['test_pr_auc']:.3f}")

    cap10 = capture_at_pct(predictions, proba_col, 0.10)
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Historical bad review rate", f"{100 * predictions['bad_review'].mean():.1f}%")
    c6.metric("Capture @10%", f"{cap10['bad_reviews_captured_pct']:.1f}%")
    c7.metric("Bad rate in top 10%", f"{cap10['bad_rate_in_segment_pct']:.1f}%")
    c8.metric("Profit @10%", f"{cap10['profit']:.0f}")

    random_capture_10 = 10.0
    uplift_capture = cap10["bad_reviews_captured_pct"] - random_capture_10
    lift_top10 = cap10["bad_rate_in_segment_pct"] / (100 * base_bad_rate) if base_bad_rate > 0 else np.nan

    c9, c10, c11, c12 = st.columns(4)
    c9.metric("Observed bad review rate", format_pct(base_bad_rate))
    c10.metric("Lift in top 10%", f"{lift_top10:.2f}x")
    c11.metric("Expected bad reviews in test", f"{expected_bad_total:.0f}")
    c12.metric("Best-model capture @10%", f"{cap10_best['bad_reviews_captured_pct']:.1f}%")

    st.markdown(
        f"""
        **Current executive reading**

        - Model chosen on validation: `{best_model_name}`, with a held-out profit score of `{chosen_row['test_profit']:.0f}`.
        - Highest held-out PR-AUC (for reference, not used to choose): `{best_pr_row['model']}` with PR-AUC `{best_pr_row['test_pr_auc']:.3f}`.
        - With `{model_name}`, flagging the top 10% risk orders captures `{cap10['bad_reviews_captured_pct']:.1f}%`
          of bad reviews, which is `{uplift_capture:.1f}` points above a random 10% policy.
        - This means the dashboard should be used to compare two distinct business questions:
          who ranks risk best, and who delivers the best operational payoff under a concrete intervention budget.
        """
    )
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(
            """
            **Business interpretation**

            - The model is useful as a ranking engine, not as a blanket binary rule.
            - The intervention budget should focus on the highest-risk slice of orders and sellers.
            - Geography, category mix and seller history are not side details: they are part of the business mechanism behind bad reviews.
            """
        )
    with right:
        summary_table = pd.DataFrame(
            [
                {"Question": "Model chosen on validation", "Answer": best_model_name},
                {"Question": "Highest held-out PR-AUC (reference)", "Answer": best_pr_row["model"]},
                {"Question": "Top-10% policy capture", "Answer": f"{cap10['bad_reviews_captured_pct']:.1f}%"},
                {"Question": "Top current driver", "Answer": feature_importance.get(best_model_name, pd.DataFrame()).head(1)['feature'].iat[0] if not feature_importance.get(best_model_name, pd.DataFrame()).empty else "n/a"},
            ]
        )
        st.dataframe(summary_table, use_container_width=True, hide_index=True)
    st.dataframe(split_summary, use_container_width=True)

with tab2:
    st.subheader("Model Comparison")
    st.dataframe(
        leaderboard[
            [
                "model",
                "val_profit",
                "train_roc_auc",
                "val_roc_auc",
                "test_profit",
                "test_roc_auc",
                "test_pr_auc",
                "test_f1",
                "test_precision",
                "test_recall",
                "threshold",
                "test_flag_rate",
            ]
        ],
        use_container_width=True,
    )

    left, right = st.columns(2)
    with left:
        fig_profit = px.bar(
            leaderboard.sort_values("test_profit"),
            x="test_profit",
            y="model",
            orientation="h",
            color="test_pr_auc",
            color_continuous_scale="Tealgrn",
            title="Operational profit by model",
        )
        st.plotly_chart(fig_profit, use_container_width=True)
    with right:
        fig_tradeoff = px.scatter(
            leaderboard,
            x="test_pr_auc",
            y="test_profit",
            size="test_flag_rate",
            color="model",
            hover_data=["threshold", "test_precision", "test_recall"],
            title="Trade-off: ranking quality vs business profit",
        )
        st.plotly_chart(fig_tradeoff, use_container_width=True)

    fi = feature_importance.get(model_name, pd.DataFrame()).head(12)
    if not fi.empty:
        fig_fi = px.bar(
            fi.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            title=f"Feature importance - {model_name}",
        )
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info(f"{model_name} does not expose a simple feature-importance view.")

    availability_df = pd.DataFrame(
        [{"model": k, "available": v} for k, v in availability.items()]
    )
    st.caption("Best tuned parameters found by the backend")
    st.dataframe(grid_summary, use_container_width=True)
    st.caption("Optional libraries available in this environment")
    st.dataframe(availability_df, use_container_width=True)

with tab3:
    st.subheader("Decision simulation")
    if decision_mode == "Top-risk orders":
        results = capture_at_pct(predictions, proba_col, top_pct / 100)
        random_bad_capture = top_pct
        random_profit = (
            predictions["bad_review"].sum() * (top_pct / 100) * BUSINESS_GAIN_TRUE_POSITIVE
            - len(predictions) * (top_pct / 100) * BUSINESS_COST_PER_FLAG
        )
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Orders flagged", f"{results['orders_flagged']:,}")
        a2.metric("Bad reviews captured", f"{results['bad_reviews_captured_pct']:.1f}%")
        a3.metric("Bad rate in flagged segment", f"{results['bad_rate_in_segment_pct']:.1f}%")
        a4.metric("Projected profit", f"{results['profit']:.0f}")
        st.caption(
            f"Random policy at the same volume would capture about {random_bad_capture:.1f}% of bad reviews "
            f"with an estimated profit around {random_profit:.0f}."
        )
    else:
        seller_table, results = seller_policy(predictions, proba_col, seller_min_orders, top_n_sellers)
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Sellers targeted", f"{min(top_n_sellers, len(seller_table))}")
        a2.metric("Orders flagged", f"{results['orders_flagged']:,}")
        a3.metric("Bad reviews captured", f"{results['bad_reviews_captured_pct']:.1f}%")
        a4.metric("Projected profit", f"{results['profit']:.0f}")
        st.dataframe(seller_table.head(top_n_sellers), use_container_width=True)

    decision_curve = []
    for pct in range(5, 55, 5):
        row = capture_at_pct(predictions, proba_col, pct / 100)
        decision_curve.append(
            {
                "top_pct_orders": pct,
                "bad_reviews_captured_pct": row["bad_reviews_captured_pct"],
                "profit": row["profit"],
            }
        )
    decision_curve = pd.DataFrame(decision_curve)
    fig_capture = px.line(
        decision_curve,
        x="top_pct_orders",
        y="bad_reviews_captured_pct",
        markers=True,
        title=f"Capture curve - {model_name}",
    )
    st.plotly_chart(fig_capture, use_container_width=True)
    st.caption(
        "This curve answers the business question: if Olist only intervenes on the riskiest slice of orders, how much dissatisfaction can it catch before the review happens?"
    )

with tab4:
    st.subheader("ROI of intervention")
    st.caption(
        "Computed on the validation period. Profit assumes that every flagged bad review is prevented, "
        "so it is an illustrative score, not money saved."
    )
    roi_plot = roi_df.copy()
    optimal_roi = roi_plot.loc[roi_plot["roi"].idxmax()] if roi_plot["roi"].notna().any() else None
    left, right = st.columns(2)
    with left:
        fig_roi = px.line(
            roi_plot,
            x="threshold",
            y="roi",
            markers=True,
            title=f"ROI by threshold - {best_model_name}",
        )
        if optimal_roi is not None:
            fig_roi.add_scatter(
                x=[optimal_roi["threshold"]],
                y=[optimal_roi["roi"]],
                mode="markers+text",
                text=[f"Optimal ROI @ {optimal_roi['threshold']:.2f}"],
                textposition="top center",
                marker=dict(size=12, color="red"),
                name="Optimal ROI",
            )
        st.plotly_chart(fig_roi, use_container_width=True)
    with right:
        fig_profit = px.line(
            roi_plot,
            x="threshold",
            y=["net_profit", "intervention_cost"],
            markers=True,
            title=f"Profit and cost by threshold - {best_model_name}",
        )
        st.plotly_chart(fig_profit, use_container_width=True)
    roi_best = roi_plot.loc[roi_plot["roi"].idxmax()] if roi_plot["roi"].notna().any() else None
    if roi_best is not None:
        st.info(
            f"Best ROI threshold: {roi_best['threshold']:.2f}. "
            f"At that point Olist flags {int(roi_best['orders_flagged'])} orders, "
            f"captures {int(roi_best['true_positives'])} true bad reviews, "
            f"and reaches ROI {roi_best['roi']:.2f}."
        )
    st.dataframe(roi_plot.sort_values("net_profit", ascending=False), use_container_width=True)

with tab5:
    st.subheader("Geographic risk view")
    geo_df = (
        predictions.groupby("customer_state")
        .agg(
            orders=("order_id", "count"),
            historical_bad_rate=("bad_review", "mean"),
            avg_predicted_risk=(proba_col, "mean"),
            flagged_share=(pred_col, "mean"),
        )
        .reset_index()
        .merge(state_centroids, on="customer_state", how="left")
        .merge(historical_state, on="customer_state", how="left", suffixes=("", "_all"))
    )
    geo_df = geo_df.merge(state_shapes, on="customer_state", how="left")

    metric = st.selectbox(
        "Map metric",
        ["historical_bad_rate", "avg_predicted_risk", "flagged_share", "orders"],
        index=1,
    )

    fig_map = px.choropleth_mapbox(
        geo_df.dropna(subset=["feature_id"]),
        geojson=state_geojson,
        locations="feature_id",
        featureidkey="properties.feature_id",
        color=metric,
        hover_name="customer_state",
        hover_data={
            "orders": ":,.0f",
            "historical_bad_rate": ":.2%",
            "avg_predicted_risk": ":.2%",
            "flagged_share": ":.2%",
            "feature_id": False,
        },
        color_continuous_scale="Turbo",
        mapbox_style="carto-positron",
        zoom=3.2,
        center=dict(lat=-14.5, lon=-52.5),
        opacity=0.65,
        title=f"Brazil state-level choropleth - {metric}",
        height=650,
    )
    fig_map.update_layout(margin=dict(l=0, r=0, t=60, b=0))
    st.plotly_chart(fig_map, use_container_width=True)
    st.dataframe(
        geo_df.sort_values(metric, ascending=False)[
            ["customer_state", "orders", "historical_bad_rate", "avg_predicted_risk", "flagged_share"]
        ],
        use_container_width=True,
    )
    st.caption(
        "Use this view to identify where the platform should prioritize seller support, logistics monitoring or targeted customer communication."
    )

with tab6:
    st.subheader("Validated hypotheses")
    st.markdown(
        """
        This tab reconnects the model outputs with the business hypotheses from the EDA.
        It helps explain which beliefs are strongly supported, which are only partially supported,
        and what each result means for Olist's operating model.
        """
    )
    st.dataframe(hypotheses_df, use_container_width=True)

with tab7:
    st.subheader("Seller and category focus")
    seller_risk = (
        predictions.groupby("seller_id")
        .agg(
            orders=("order_id", "count"),
            actual_bad_rate=("bad_review", "mean"),
            avg_predicted_risk=(proba_col, "mean"),
            flagged_share=(pred_col, "mean"),
        )
        .query("orders >= 10")
        .sort_values(["avg_predicted_risk", "orders"], ascending=[False, False])
        .reset_index()
    )
    seller_risk["expected_bad_reviews"] = seller_risk["orders"] * seller_risk["avg_predicted_risk"]
    category_risk = (
        predictions.groupby("product_category")
        .agg(
            orders=("order_id", "count"),
            actual_bad_rate=("bad_review", "mean"),
            avg_predicted_risk=(proba_col, "mean"),
        )
        .query("orders >= 30")
        .sort_values(["avg_predicted_risk", "orders"], ascending=[False, False])
        .reset_index()
    )
    category_risk["expected_bad_reviews"] = category_risk["orders"] * category_risk["avg_predicted_risk"]

    rank_mode = st.radio(
        "Prioritize entities by",
        ["Average predicted risk", "Expected bad reviews"],
        horizontal=True,
    )
    seller_sort_col = "avg_predicted_risk" if rank_mode == "Average predicted risk" else "expected_bad_reviews"
    category_sort_col = "avg_predicted_risk" if rank_mode == "Average predicted risk" else "expected_bad_reviews"
    seller_view = seller_risk.sort_values([seller_sort_col, "orders"], ascending=[False, False])
    category_view = category_risk.sort_values([category_sort_col, "orders"], ascending=[False, False])

    left, right = st.columns(2)
    with left:
        st.markdown("**Highest-priority sellers**")
        st.dataframe(seller_view.head(20), use_container_width=True)
    with right:
        st.markdown("**Highest-priority categories**")
        st.dataframe(category_view.head(20), use_container_width=True)

    fig_cat = px.bar(
        category_view.head(12).sort_values(category_sort_col),
        x=category_sort_col,
        y="product_category",
        orientation="h",
        title=f"Category priority - {model_name}",
    )
    st.plotly_chart(fig_cat, use_container_width=True)
    st.caption(
        "Average risk highlights fragile entities; expected bad reviews highlights where total business impact is largest. Both views are useful."
    )
