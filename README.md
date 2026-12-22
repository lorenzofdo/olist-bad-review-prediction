# Olist — Bad Review Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

### AI Impact Analysis in Business · Universidad Alfonso X el Sabio · 2026

**Lorenzo Ferrer De Oya · Ariel Nuñez Valencia**

---

## Project overview

This project predicts which Olist marketplace orders are likely to receive a bad review (≤ 2 stars) at the moment of order approval — before delivery has occurred — and translates that prediction into operational intervention decisions.

## Results at a glance

Chronological 70/15/15 split; all figures come from the outputs of `notebook_olist_integrated_business.ipynb` (test set).

| Model | Test ROC-AUC | Test PR-AUC | Test F1 | Profit (R$) |
|---|---|---|---|---|
| **XGBoost** (best profit) | 0.625 | 0.195 | 0.226 | **2,942** |
| **LightGBM** (best PR-AUC) | 0.625 | **0.197** | 0.226 | 2,805 |
| CatBoost | 0.622 | 0.194 | 0.221 | 2,776 |
| Random Forest | 0.622 | 0.185 | 0.225 | 2,599 |
| Logistic Regression | 0.625 | 0.180 | 0.217 | 2,204 |
| Dummy baseline | 0.500 | 0.102 | 0.000 | — |

- Flagging the **top 10 % riskiest orders captures 22.7 % of bad reviews**, 2.3× a random policy; the top 20 % captures 35.4 %.
- The strongest signal of a bad review is lateness: **9.3 % bad reviews for on-time orders vs 80.1 % for orders 8–14 days late**. Lateness is only known after delivery, so it is **excluded** from the model on purpose: the prediction is made at approval time.
- Honest takeaway: at approval time the signal is weak (ROC-AUC ≈ 0.62). The value comes from **ranking** orders for cheap proactive interventions, not from precise classification.

| File | Purpose |
|---|---|
| `notebook_eda_domain.ipynb` | Domain knowledge + rich EDA (10 sections, 18 code cells) |
| `notebook_olist_integrated_business.ipynb` | Leakage-aware modelling + business analysis (8 sections, 24 code cells) |
| `dashboard_backend.py` | Model training, artifact generation, business scoring logic |
| `app.py` | Streamlit interactive dashboard |
| `requirements.txt` | Pinned Python dependencies |
| `docs/presentation.pdf` | Final presentation with real notebook outputs |

---

## Dataset

**Brazilian E-Commerce Public Dataset by Olist**
[Kaggle — olistbr/brazilian-ecommerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

9 relational CSV tables · ~100K orders · 2016–2018 · Brazil

```
olist/
├── olist_orders_dataset.csv
├── olist_order_items_dataset.csv
├── olist_order_reviews_dataset.csv
├── olist_order_payments_dataset.csv
├── olist_customers_dataset.csv
├── olist_sellers_dataset.csv
├── olist_products_dataset.csv
├── olist_geolocation_dataset.csv
└── product_category_name_translation.csv
```

Download and unzip into an `olist/` folder at the project root:

```bash
pip install kaggle
kaggle datasets download -d olistbr/brazilian-ecommerce --unzip -p olist/
```

---

## Installation

Python 3.9+ required.

```bash
pip install -r requirements.txt
```

Key pinned versions: `streamlit==1.30.0`, `scikit-learn==1.6.1`, `xgboost==3.1.1`, `lightgbm==4.6.0`, `optuna==4.3.0`, `geopandas==1.0.1`.

`catboost` is unpinned — install the latest stable version. If the pinned install fails on your platform:

```bash
pip install catboost
```

---

## Notebooks

### 1. `notebook_eda_domain.ipynb` — EDA & Domain Knowledge

Run first. Self-contained: loads all 9 CSVs and runs independently.

**Sections:**

1. Data Quality Assessment — missing values per table, join integrity
2. Target Variable Deep Dive — score distribution, threshold sensitivity, response times
3. Operational Analysis — delivery delay vs bad review rate, approval delay, freight ratio
4. Geographic Analysis — bad review rate by state, cross-state vs same-state orders
5. Seller Analysis — power law (Lorenz curve), bad rate by tier, concentration curve
6. Product & Category Analysis — top/bottom categories, photo count effect, weight vs delay
7. Payment Analysis — payment type and installments vs bad review rate
8. Review Text Analysis — word frequency in bad vs good reviews (Portuguese)
9. Correlation Matrix & Multivariate Analysis
10. EDA Summary — 10 business findings + 5 pre-model hypotheses

**Key finding:** bad review rate rises from ~9% for on-time deliveries to ~80% for orders 8–14 days late. `is_late` has the highest Pearson correlation with `bad_review` (+0.364) but is excluded from the predictive model — it is only observable after delivery.

---

### 2. `notebook_olist_integrated_business.ipynb` — Modelling & Business Analysis

Run second. Depends on the same `olist/` data folder.

**Sections:**

1. Data Quality and Dataset Structure — missing %, duplicate keys, join quality, date anomalies
2. Core Target Definition and Diagnostic EDA — score definition, delivery plots, seller stats
3. Leakage Boundary and Prediction Moment — explicit allowed vs excluded feature list
4. Modelling Base Table and Leakage-Aware Features — seller history via `shift(1) + expanding window`
5. Temporal Split, Feature Set and Model Registry — 70/15/15 chronological split, 8 models
6. Model Testing and Threshold Selection — GridSearchCV + TimeSeriesSplit, business profit threshold
7. Business Interpretation and Operational Actions — capture curve, seller risk table, 4 actions
8. Final Conclusions

**Models trained:**

| Model | Family | Role |
|---|---|---|
| Dummy | Baseline | Honest lower bound |
| Decision Tree | Tree | Explainable rules for managers |
| Logistic Regression | Linear | Interpretable coefficients for governance |
| Random Forest | Bagging | Stable feature-importance benchmark |
| XGBoost | Boosting | Strong tabular industry benchmark |
| LightGBM | Boosting | Efficient production-oriented boosting |
| CatBoost | Boosting | Native categorical handling |
| MLP | Neural | Tabular deep-learning reference |
| Stacking (RF + XGB + LightGBM) | Ensemble | Business uplift check |

**Business threshold metric:** `profit = TP × 25 − (TP + FP) × 4`

**Leakage boundary — excluded features:**

- `delivery_delay_days`, `is_late`, `carrier_delay_h` — realized after delivery
- `review_score`, review text, review timestamps — outcome variables

**Seller history features** — computed with `shift(1) + expanding window` per seller (chronologically sorted), so each order only sees the seller's history from prior orders. In production, these must be recomputed at each approval using only previously closed orders — never including the current order's outcome.

---

## Dashboard

### Running

```bash
streamlit run app.py
```

**First run:** `dashboard_backend.py` trains all models, builds predictions, computes seller and geographic aggregations, and caches everything to `artifacts/dashboard_artifacts.pkl`. This takes **5–10 minutes** on a standard laptop.

**Subsequent runs:** artifacts load from cache. The dashboard starts in seconds.

To force a full retrain (e.g. after changing model parameters):

```bash
rm -rf artifacts/
streamlit run app.py
```

### Dashboard tabs

| Tab | Content |
|---|---|
| Overview | KPIs: best model by profit, capture @10%, bad review rate, business profit · executive summary |
| Model Comparison | Leaderboard, profit bar chart, feature importance per model, library availability |
| Decision Simulator | Order-level policy (flag top N%) or seller-level policy (top K sellers) · capture curve · projected profit vs random baseline |
| Geography | Scatter map of Brazil by state — historical bad rate, predicted risk, flagged share, order volume |
| Sellers & Categories | Highest-risk sellers table (min 10 orders), highest-risk categories, category risk chart |

### Key constants in `dashboard_backend.py`

```python
BUSINESS_GAIN_TRUE_POSITIVE = 25        # R$ saved per averted bad review
BUSINESS_COST_PER_FLAG      = 4         # R$ cost per proactive intervention per order
CACHE_VERSION = "v3_grid_roi_hypotheses_geo_clip" # bump to invalidate and retrain
DATA_DIR  = Path("olist")               # dataset folder
CACHE_DIR = Path("artifacts")           # auto-generated cache folder
```

---

## Business context

| Metric | Value |
|---|---|
| Bad review rate (overall) | 14.7% |
| Optimal classification threshold | ~0.20 (profit-maximising) |
| Bad reviews captured at 10% intervention | ~22.7% |
| Uplift over random policy at 10% | +12.7 pp |

**Recommended policy:** flag the top 15–20% of orders by predicted risk score at approval time. Each intervention costs R$4; each averted bad review saves ~R$25.

**Four operational actions (from Section 7 of the modelling notebook):**

1. Pre-empt risky orders — proactive contact (coupon, ETA update) for high-risk flagged orders
2. Seller monitoring — track sellers with persistently high `seller_bad_rate_last20`
3. Category-specific playbooks — tailored delivery SLAs for high-risk categories
4. Operational root-cause fixing — fulfilment and delay management as structural levers

---

## Notes

- `geopandas` is used in `dashboard_backend.py` for state centroid computation. If unavailable, centroids fall back to hardcoded lat/lon.
- The `artifacts/` folder is not included in the repository. It is generated automatically on the first dashboard run.
- The EDA notebook and the modelling notebook are designed to be run independently — they both load raw CSVs from `olist/` and do not share state between sessions.
