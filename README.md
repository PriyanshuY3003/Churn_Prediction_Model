# Part 3: Churn Prediction Model & Model Card
## D2C Customer Churn Intelligence Capstone

Binary classification model to predict D2C personal-care customer churn in the next 60 days, with full model evaluation, SHAP interpretability, error analysis, and a structured model card.

---

## What's Included

| File | Description |
|---|---|
| `churn_model.ipynb` | Full modeling notebook (16 cells): data loading, leakage check, feature prep, baseline, XGBoost, evaluation, SHAP, error analysis, model saving |
| `model.pkl` | Trained XGBoost model (joblib-serialised) |
| `metrics.json` | ROC-AUC, PR-AUC, F1, precision, recall, confusion matrix for val + test |
| `error_analysis.md` | False positive and false negative analysis with 10 real customer IDs |
| `model_card.md` | Structured model documentation: intended use, data, performance, limitations, ethical risks, monitoring needs |
| `requirements.txt` | Python dependencies |
| `charts/` | All evaluation charts (ROC, PR, confusion matrix, threshold sweep, SHAP, probability distribution) |
| `data/` | Place data files here (see Data section below) |

---

## Quick Results

| Metric | XGBoost (Test) | Logistic Regression (Val) |
|---|---|---|
| ROC-AUC | **0.8762** | 0.8849 |
| PR-AUC | **0.8634** | 0.8696 |
| Recall (churn) | **0.8214** | 0.7755 |
| Precision (churn) | **0.7931** | 0.8063 |
| F1 (churn) | **0.8070** | 0.7906 |
| Accuracy | 0.8036 | 0.8214 |

Decision threshold: **0.48** (business-justified; see model card)

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/churn-capstone-part3.git
cd churn-capstone-part3
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add data
Place the following files in the `data/` folder:
- `rfm_modeling_snapshot.csv` ← primary modeling file
- `customers.csv` ← optional (for reference)

### 4. Run the notebook
```bash
jupyter notebook churn_model.ipynb
```
Run all cells top to bottom. Outputs: `model.pkl`, `metrics.json`, chart PNGs.

---

## Load the Saved Model

```python
import joblib
import pandas as pd

# Load model
model = joblib.load('model.pkl')

# Prepare a feature row (must match training feature order)
features = {
    'city_tier': 1,            # label-encoded
    'age_group': 0,
    'acquisition_channel': 2,
    'loyalty_tier': 3,         # 3 = 'Not_Enrolled'
    'preferred_category': 4,
    'marketing_consent': 1,
    'recency_days': 45,
    'frequency_180d': 3,
    'monetary_180d': 2200.0,
    'return_rate_180d': 0.0,
    'avg_discount_pct_180d': 0.15,
    'avg_rating_180d': 3.8,
    'category_diversity_180d': 2,
    'ticket_count_90d': 0,
    'negative_ticket_rate_90d': 0.0,
    'avg_resolution_hours_90d': 0.0,
    'days_since_signup': 280,
    'sessions_30d': 5,
    'product_views_30d': 12,
    'cart_adds_30d': 2,
    'wishlist_adds_30d': 1,
    'abandoned_carts_30d': 1,
    'email_opens_30d': 3,
    'campaign_clicks_30d': 0,
    'last_visit_days_ago': 4
}

X = pd.DataFrame([features])
churn_prob = model.predict_proba(X)[0][1]
predicted_class = int(churn_prob >= 0.48)

print(f"Churn Probability : {churn_prob:.4f}")
print(f"Predicted Class   : {'CHURN' if predicted_class else 'RETAIN'}")
```

---

## Key Design Decisions

### Why XGBoost?
- Handles mixed feature types (encoded categoricals + numeric RFM) without preprocessing overhead
- Supports SHAP for interpretability out of the box
- `early_stopping_rounds` prevents overfitting on validation set
- Robust to outliers in `gross_amount` / `monetary_180d`

### Why threshold 0.48?
Missing a churner (False Negative) is estimated to cost ~11× more than a false alarm (False Positive). A sweep across thresholds showed 0.48 achieves balanced precision and recall (both 0.78+) without over-flagging retained customers.

### Why `loyalty_tier` nulls → "Not_Enrolled"?
The nulls are not missing at random — they mean the customer was never enrolled in the loyalty programme. Encoding them as a separate label correctly captures that group's distinct churn behavior.

---

## Leakage Prevention

The notebook includes a dedicated leakage check cell (Cell 3) that:
1. Scans for column names containing future-tense keywords (`next`, `after`, `post`, etc.)
2. Confirms `snapshot_date` is constant (2025-09-30) — no temporal leakage
3. Verifies no order-date columns appear in the feature matrix
4. Explicitly excludes `churn_next_60d` (target), `split`, `customer_id`, and `snapshot_date` from `X`

---

## Repository Structure

```
churn-capstone-part3/
├── README.md
├── requirements.txt
├── churn_model.ipynb       ← run this
├── model.pkl               ← trained XGBoost
├── metrics.json            ← all evaluation numbers
├── error_analysis.md       ← FP/FN analysis, 10 customer examples
├── model_card.md           ← full model documentation
├── charts/
│   ├── roc_pr_curves.png
│   ├── confusion_matrices.png
│   ├── threshold_sweep.png
│   ├── feature_importance.png
│   ├── shap_summary.png
│   └── prob_distribution.png
└── data/
    └── rfm_modeling_snapshot.csv   ← add here
```
