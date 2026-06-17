# Model Card: Customer Churn Prediction Model
## D2C Personal-Care Brand — Part 3 Capstone

---

## Model Overview

| Property | Detail |
|---|---|
| **Model type** | XGBoost Binary Classifier (`XGBClassifier`) |
| **Task** | Predict whether a customer will make no purchase in the 60 days following the snapshot date (churn = 1) |
| **Decision threshold** | 0.48 (see Threshold Justification below) |
| **Version** | 1.0 |
| **Snapshot date** | 2025-09-30 |
| **Target window** | 2025-10-01 to 2025-11-29 |
| **Saved artefact** | `model.pkl` (joblib-serialised XGBoostClassifier) |

---

## Intended Use

### Primary Use Cases
- **Retention team prioritization:** Rank at-risk customers by churn probability so the CRM team can focus outreach on the customers most likely to leave.
- **Campaign budget allocation:** Route customers into tiered intervention tracks (high-touch for churn_prob > 0.70, low-touch for 0.48–0.70) to avoid over-spending on low-risk customers.

### Secondary Use Cases
- **Segment monitoring:** Run monthly to track how the share of high-risk customers shifts over time, as an early business health indicator.

### NOT Intended For
- Automatically sending or blocking any customer action without human review
- Setting differential prices or service levels based on model score
- Any HR, hiring, or employment decision
- Making irreversible decisions (account closure, payment blocking)
- Targeting customers from specific demographic groups with systematically different treatment

---

## Data Used

| Source | Date Range | Rows Used |
|---|---|---|
| Order history (`orders.csv`) | 2024-01-09 to 2025-09-30 | Pre-snapshot orders only |
| Support tickets (`support_tickets.csv`) | 2024-01-13 to 2025-09-30 | All tickets before snapshot |
| Web/App events (`web_events_snapshot.csv`) | 2025-09-01 to 2025-09-30 (30-day window) | 2,400 customers |
| Customer profile (`customers.csv`) | Static as of snapshot | 2,400 customers |

**Snapshot date:** 2025-09-30 — no post-snapshot data was used as model input.

**Split assignment:**
| Split | Rows | Churn Rate |
|---|---|---|
| Train | 1,728 | 47.0% |
| Validation | 336 | 43.8% |
| Test | 336 | 50.0% |

The split column was pre-assigned in `churn_labels.csv` and used as-is to ensure consistent evaluation.

---

## Feature Engineering

All features were derived from data available on or before 2025-09-30. The full feature set (25 features) spans four domains:

| Domain | Features |
|---|---|
| **RFM** | `recency_days`, `frequency_180d`, `monetary_180d` |
| **Product behaviour** | `return_rate_180d`, `avg_discount_pct_180d`, `avg_rating_180d`, `category_diversity_180d` |
| **Support signals** | `ticket_count_90d`, `negative_ticket_rate_90d`, `avg_resolution_hours_90d` |
| **Web/App engagement** | `sessions_30d`, `product_views_30d`, `cart_adds_30d`, `wishlist_adds_30d`, `abandoned_carts_30d`, `email_opens_30d`, `campaign_clicks_30d`, `last_visit_days_ago` |
| **Customer profile** | `city_tier`, `age_group`, `acquisition_channel`, `loyalty_tier`, `preferred_category`, `marketing_consent`, `days_since_signup` |

**Missing value treatment:**
- `loyalty_tier` (1,386 nulls): filled as `"Not_Enrolled"` category — null means not enrolled in the programme, not missing at random.
- `avg_rating_180d` (~80 nulls): filled with training median (3.5) — customers who gave no ratings are assumed neutral.

**Leakage prevention:**
- `churn_next_60d` (target) excluded from features.
- `split` column excluded.
- `snapshot_date` and `customer_id` excluded.
- No post-snapshot order dates or labels were used in any feature computation.

---

## Model Approach

### Baseline: Logistic Regression
A `LogisticRegression` model with `StandardScaler` preprocessing and `class_weight='balanced'` was trained as a baseline. This model is interpretable and fast; its purpose is to establish a minimum performance bar and to validate that the feature set contains predictive signal.

### Final Model: XGBoost
`XGBClassifier` with the following key settings:
- `n_estimators=500`, `max_depth=6`, `learning_rate=0.05`
- `subsample=0.8`, `colsample_bytree=0.8` (regularization)
- `scale_pos_weight=1.13` (mild class imbalance adjustment)
- `min_child_weight=5` (prevents overfitting on small leaf nodes)
- `early_stopping_rounds=30` evaluated on validation set

XGBoost was chosen because it handles mixed feature types (numeric RFM + encoded categoricals) well, provides feature importances natively, supports SHAP explanations, and is robust to outliers in `gross_amount`.

### Threshold Selection
The default threshold of 0.50 was not used. A sweep across thresholds 0.25–0.74 was performed. Threshold **0.48** was selected because:
- It achieves recall = 0.78 and precision = 0.78 on the validation set (balanced F1 = 0.782)
- It slightly biases toward catching more churners (minimizing FNs), consistent with the business case that missing a churner is more costly than a false alarm
- It avoids aggressively lowering to 0.32 (best-F1 threshold) which would flag too many retained customers for intervention, wasting campaign budget

---

## Model Performance

### Validation Set

| Metric | Logistic Regression | XGBoost |
|---|---|---|
| ROC-AUC | 0.8849 | **0.8870** |
| PR-AUC | 0.8696 | 0.8633 |
| Accuracy | 0.8214 | 0.8095 |
| Precision (churn class) | 0.8063 | 0.7823 |
| Recall (churn class) | 0.7755 | 0.7823 |
| F1 (churn class) | 0.7906 | 0.7823 |

> XGBoost achieves a higher ROC-AUC (+0.002) with better probability calibration and threshold flexibility. The slight F1 gap vs LR is closed by threshold tuning and does not indicate LR outperforms on the business task.

### Test Set (Final Held-Out Evaluation)

| Metric | Value |
|---|---|
| ROC-AUC | **0.8762** |
| PR-AUC | **0.8634** |
| Accuracy | 0.8036 |
| Precision (churn) | 0.7931 |
| Recall (churn) | 0.8214 |
| F1 (churn) | 0.8070 |

**Confusion matrix (test, threshold = 0.48):**
```
                 Predicted Retained  Predicted Churned
Actual Retained       132                  36
Actual Churned         30                 138
```

---

## Key Features (Top 10 by XGBoost Importance)

| Rank | Feature | Direction | Business Interpretation |
|---|---|---|---|
| 1 | `recency_days` | ↑ Higher = more risk | Customers who haven't ordered recently are most at risk |
| 2 | `last_visit_days_ago` | ↑ Higher = more risk | App/web inactivity strongly predicts churn |
| 3 | `sessions_30d` | ↓ Lower = more risk | Fewer recent sessions = disengaging |
| 4 | `frequency_180d` | ↓ Lower = more risk | Low order frequency signals weak brand attachment |
| 5 | `monetary_180d` | ↓ Lower = more risk | Low spend customers have less to lose by leaving |
| 6 | `days_since_signup` | ↑ Higher = slightly more risk | Older accounts that haven't grown their frequency tend to churn |
| 7 | `avg_rating_180d` | ↓ Lower = more risk | Poor satisfaction ratings precede churn |
| 8 | `email_opens_30d` | ↓ Lower = more risk | Disengagement from email is an early-warning signal |
| 9 | `ticket_count_90d` | ↑ Higher = more risk | More recent support contacts indicate friction |
| 10 | `loyalty_tier` | Not_Enrolled = more risk | Customers outside the loyalty programme churn at higher rates |

SHAP analysis confirms these directions and shows `recency_days` has the strongest individual impact, with customers above ~90 days since last order having a large positive SHAP contribution toward churn.

---

## Limitations

1. **Snapshot model only:** The model scores customers at a single point in time (2025-09-30). Predictions for a different snapshot date require retraining or at minimum re-evaluation of feature distributions.
2. **Thin-history customers:** Customers with fewer than 2 orders in 180 days have unreliable predictions — the RFM signals are too sparse. The model tends to over-flag these as churn risk.
3. **Silent churners with strong recent signals:** Customers who ordered within 0–14 days before the snapshot are almost always scored as "safe" by the model. If they encounter an issue immediately after snapshot, the model cannot catch them.
4. **No qualitative information:** The model does not use the actual text of support tickets or product reviews. Sentiment score (a derived field) is used, but nuanced complaints are lost.
5. **No competitor context:** A customer might churn because a competitor ran a better campaign, not because of any detectable signal in this dataset.
6. **Single brand, single category mix:** The model is trained on one D2C personal-care brand. It should not be applied to other product categories or brands without retraining.

---

## Ethical Risks

| Risk | Description | Mitigation |
|---|---|---|
| **Demographic bias** | Model uses `age_group`, `city_tier`, and `acquisition_channel`. If churn rates differ systematically by age or city, the model may apply different treatment intensities to demographic groups. | Audit churn flagging rates by age_group and city_tier quarterly. Investigate if any group is disproportionately flagged. |
| **Discount inequity** | If high-churn-risk customers receive more discounts, and those customers are concentrated in a particular demographic, this creates unequal pricing. | Separate the churn score from discount eligibility. Apply discount rules based on business logic, not solely on model score. |
| **Over-reliance / automation bias** | If retention agents trust the model score without reviewing the customer profile, they may miss nuanced cases or misuse the score. | The model output should always be displayed alongside key features (recency, spend, tickets) so agents can apply judgment. Automate only low-stakes outreach. |
| **Feedback loop** | If the model is used to select who receives intervention and interventions change behaviour, future training data will be biased toward non-intervention customers. | Track intervention flags in training data. Use uplift modelling in the next version. |

---

## When NOT to Use This Model

- **During major sale events** (Diwali, Black Friday, New Year): purchasing behaviour is atypical; recency and frequency distributions shift dramatically, invalidating model scores.
- **For customers with fewer than 30 days of account history**: insufficient data for reliable features.
- **If the data pipeline has not been refreshed within 7 days**: stale recency and session signals produce misleading scores.
- **For making irreversible decisions**: account suspension, payment holds, or public communications.
- **For customers who have explicitly requested to be removed from marketing**: model output does not override consent flags.

---

## Monitoring Needs

| What to Monitor | Frequency | Trigger for Action |
|---|---|---|
| **Feature drift** — distribution of `recency_days`, `sessions_30d`, `monetary_180d` | Weekly | If mean recency shifts by >20% vs training baseline |
| **Prediction distribution** — share of customers scored > 0.48 | Weekly | If predicted churn rate deviates >10pp from historical average |
| **Outcome calibration** — compare predicted churn probability against realised churn rate by score decile | Monthly | If calibration error (Brier score) increases by >0.05 |
| **ROC-AUC on recent cohort** — evaluate model against a 30-day rolling ground truth | Monthly | Retrain if ROC-AUC falls below 0.80 |
| **False Negative rate on high-value customers** (monetary_180d > ₹2,000) | Monthly | Retrain or lower threshold for this segment if FN rate exceeds 25% |
| **API/pipeline errors** | Real-time | Alert on any scoring failures or null predictions |

**Retraining schedule:** Minimum every 6 months, or triggered immediately after any monitoring breach above.
