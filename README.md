# Olist — Bad Review Prediction

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

### AI Impact Analysis in Business · Universidad Alfonso X el Sabio · 2026

**Lorenzo Ferrer De Oya · Ariel Nuñez Valencia**

---

## Project overview

This project predicts which Olist marketplace orders are likely to receive a bad review (≤ 2 stars) at the moment of order approval — before delivery has occurred — and translates that prediction into operational intervention decisions.

## Results at a glance

Chronological 70/15/15 split; model figures come from the outputs of `notebook_olist_integrated_business.ipynb` and lateness figures from `notebook_eda_domain.ipynb`. The model and its threshold are chosen on validation; the test columns are only for measurement.

| Model | Validation profit | Test ROC-AUC | Test PR-AUC | Test profit |
|---|---|---|---|---|
| **CatBoost** (chosen on validation) | **5,338** | 0.596 | 0.181 | 2,047 |
| Decision Tree | 5,133 | 0.599 | 0.159 | 2,134 |
| LightGBM | 5,104 | 0.600 | 0.180 | 2,237 |
| Logistic Regression | 4,501 | 0.602 | 0.173 | 1,673 |
| XGBoost | 4,356 | 0.592 | 0.177 | 2,200 |
| Random Forest | 4,069 | 0.590 | 0.172 | 2,146 |
| Stacking | 3,542 | 0.584 | 0.163 | 1,616 |
| MLP | 3,283 | 0.598 | 0.168 | −276 |
| Dummy baseline | 0 | 0.500 | 0.102 | 0 |

- Flagging the **top 10 % riskiest orders captures 21.8 % of bad reviews** (95 % interval: 20.1–23.6 %), about 2.2× a random policy; the top 20 % captures 32.1 %.
- The strongest signal of a bad review is lateness: **9.3 % bad reviews for orders on time vs 80.2 % for orders 8–14 days late**. Lateness is only known after delivery, so it is **excluded** from the model on purpose: the prediction is made at approval time.
- Honest takeaway: at approval time the signal is weak (test ROC-AUC ≈ 0.60). The value comes from **ranking** orders for cheap proactive interventions, not from precise classification.

### How leakage and overfitting are controlled

- **History as it was known.** A past review counts only if it had been answered before the order was approved, and a past delay only if that parcel had been delivered. An earlier version simply shifted the table by one order and reported 22.7 %; that let in reviews that did not exist yet.
- **Labels too.** Training rows whose review was answered after the next period starts are removed, both between splits and inside each cross-validation fold.
- **No test-set decisions.** Imputation is fitted on training data, and the model, the threshold and the ROI curve use validation.
- **Overfitting check.** The same CatBoost model scores ROC-AUC 0.659 on training and 0.650 on validation. The drop to 0.596 on test appears in every model family, which points to change over time.
- **Tests.** `tests/test_features.py` changes every future outcome and checks that past features stay identical.

### Limits

- `purchase_month` is a strong driver with less than two years of data, so part of its signal may not repeat.
- The threshold does not transfer well over time: a fixed share of orders to review is more stable than a fixed score.
- Orders later canceled or unavailable, and orders without a review, are left out.
- Profit assumes that every flagged bad review is prevented. It is an illustrative score, not money saved.
- The test period was measured more than once while these fixes were made.

| File | Purpose |
|---|---|
| `notebook_eda_domain.ipynb` | Domain knowledge + rich EDA (10 sections, 18 code cells) |
| `notebook_olist_integrated_business.ipynb` | Leakage-aware modelling + business analysis (8 sections, 24 code cells) |
| `features.py` | Point-in-time history, label purging and temporal folds |
| `model_registry.py` | Candidate models and grids, shared by notebook and dashboard |
| `tests/test_features.py` | Leakage tests |
| `dashboard_backend.py` | Model training, artifact generation, business scoring logic |
| `app.py` | Streamlit interactive dashboard |
| `requirements.txt` | Python dependencies |
| `docs/presentation.pdf` | Original course presentation; its model results predate the leakage fix |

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

Tested with Python 3.11.

```bash
pip install -r requirements.txt
```

Key pinned versions: `streamlit==1.30.0`, `scikit-learn==1.6.1`, `xgboost==3.1.1`, `lightgbm==4.6.0`, `optuna==4.3.0`, `geopandas==1.0.1`.

`catboost` is unpinned — install the latest stable version. If the pinned install fails on your platform:

```bash
pip install catboost
```

Run the leakage tests with:

```bash
pip install pytest
python -m pytest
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

**Key finding:** bad review rate rises from ~9% for on-time deliveries to ~80% for orders 8–14 days late. `is_late` has the highest Pearson correlation with `bad_review` (+0.396) but is excluded from the predictive model — it is only observable after delivery.

---

### 2. `notebook_olist_integrated_business.ipynb` — Modelling & Business Analysis

Run second. Depends on the same `olist/` data folder.

**Sections:**

1. Data Quality and Dataset Structure — missing %, duplicate keys, join quality, date anomalies
2. Core Target Definition and Diagnostic EDA — score definition, delivery plots, seller stats
3. Leakage Boundary and Prediction Moment — explicit allowed vs excluded feature list
4. Modelling Base Table and Leakage-Aware Features — seller and category history as known at approval
5. Temporal Split, Feature Set and Model Registry — 70/15/15 chronological split, 8 models
6. Model Testing and Threshold Selection — GridSearchCV with purged temporal folds, business profit threshold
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

**Seller and category history** — computed in `features.py` with only the reviews answered and the parcels delivered before each approval. Production must apply the same rule.

---

## Dashboard

### Running

```bash
streamlit run app.py
```

**First run:** `dashboard_backend.py` trains all models, builds predictions, computes seller and geographic aggregations, and caches everything to `artifacts/dashboard_artifacts.pkl`. This can take **20 minutes or more**, depending on the machine.

**Subsequent runs:** artifacts load from cache. The dashboard starts in seconds.

To force a full retrain (e.g. after changing model parameters):

```bash
rm -rf artifacts/
streamlit run app.py
```

### Dashboard tabs

| Tab | Content |
|---|---|
| Overview | KPIs: model chosen on validation, capture @10%, bad review rate, business profit · executive summary |
| Model Comparison | Leaderboard, profit bar chart, feature importance per model, library availability |
| Decision Simulator | Order-level policy (flag top N%) or seller-level policy (top K sellers) · capture curve · projected profit vs random baseline |
| Geography | Scatter map of Brazil by state — historical bad rate, predicted risk, flagged share, order volume |
| Sellers & Categories | Highest-risk sellers table (min 10 orders), highest-risk categories, category risk chart |

### Key constants in `dashboard_backend.py`

```python
BUSINESS_GAIN_TRUE_POSITIVE = 25        # assumed R$ value of an averted bad review
BUSINESS_COST_PER_FLAG      = 4         # R$ cost per proactive intervention per order
CACHE_VERSION = "v4_point_in_time_history" # bump to invalidate and retrain
DATA_DIR  = Path("olist")               # dataset folder
CACHE_DIR = Path("artifacts")           # auto-generated cache folder
```

---

## Business context

| Metric | Value |
|---|---|
| Bad review rate (overall) | 14.7% |
| Classification threshold chosen on validation | 0.20 |
| Bad reviews captured at 10% intervention | 21.8% |
| Uplift over random policy at 10% | +11.8 pp |

**Recommended policy:** review a fixed share of orders, starting with the riskiest 10%. The project assumes R$4 per intervention and R$25 per averted bad review; both should be replaced with real costs.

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
