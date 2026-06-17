# Error Analysis Report
## Churn Prediction Model — Part 3
### D2C Customer Churn Intelligence Capstone

---

## Overview

| Metric | Value |
|---|---|
| Evaluation set | Test set (n = 336) |
| True Positives — correctly flagged churners | 138 |
| True Negatives — correctly retained | 132 |
| False Positives — predicted churn, customer stayed | 36 |
| False Negatives — missed churner, predicted stayed | 30 |
| Decision threshold | 0.48 |
| Test ROC-AUC | 0.8762 |
| Test F1 (churn class) | 0.8070 |

**Error cost framing:**
- **False Negatives (FN) are more costly.** A missed churner means the customer leaves with zero intervention. Lost lifetime value, lost word-of-mouth, zero recovery opportunity.
- **False Positives (FP) waste campaign budget.** A healthy customer receives a discount they didn't need. This dilutes margin but does not lose the customer; it may even reinforce loyalty.
- Based on this asymmetry, the threshold was set at 0.48 rather than the default 0.50, slightly biasing toward recall.

---

## False Positive Analysis

*Predicted churn — Customer actually remained active*

These are customers the model flagged as high-risk but who made at least one purchase in the 60-day window after snapshot.

| # | Customer ID | Churn Prob | Recency (days) | Orders (180d) | Spend (180d ₹) | Sessions (30d) | Key Signals |
|---|---|---|---|---|---|---|---|
| FP-1 | CUST02364 | 0.934 | 153 | 2 | ₹1,091 | 1 | Very high recency, almost zero web activity, no loyalty tier |
| FP-2 | CUST00961 | 0.908 | 151 | 2 | ₹1,379 | 2 | Long gap since last order, low app engagement |
| FP-3 | CUST01744 | 0.875 | 111 | 1 | ₹1,021 | 3 | Only 1 order in 180d, average rating 1.0 (very low) |
| FP-4 | CUST02313 | 0.844 | 171 | 1 | ₹583 | 3 | Silver tier but very low frequency and high recency |
| FP-5 | CUST01592 | 0.839 | 117 | 1 | ₹501 | 8 | Silver tier with decent sessions but low purchase frequency |

### Why the Model Was Wrong on FPs

**Pattern 1 — Periodic / seasonal buyers (FP-1, FP-2):**
Customers with 150+ day gaps between purchases appear churned by all behavioral signals but sometimes return. The model cannot distinguish between a customer in a natural buying cycle (every 5–6 months) versus a true churner. Without purchase frequency seasonality data, this is a hard case.

**Pattern 2 — Low-engagement lurkers who eventually convert (FP-3, FP-5):**
Customers who browse very little but still make low-frequency, high-value purchases. The model correctly identifies low recency and low sessions as risk signals, but these customers may have off-app triggers (word-of-mouth, in-store).

**Pattern 3 — New-to-brand customers building trust (FP-4):**
A customer with only 1 order but a Silver tier flag and moderate sessions may have been evaluating the brand. The model treats this as risk but the customer re-engaged.

**Business Risk of FPs:**
The 36 FPs in the test set represent customers who would receive unnecessary retention interventions (free shipping vouchers, bundle discounts averaging ₹25–₹40 per campaign). Estimated wasted spend: 36 × ₹30 = **₹1,080 per cohort**. Low financial impact; potential upside is that some interventions reinforce satisfaction.

---

## False Negative Analysis

*Predicted retained — Customer actually churned*

These are customers the model believed were safe but who made no purchase in the 60-day target window.

| # | Customer ID | Churn Prob | Recency (days) | Orders (180d) | Spend (180d ₹) | Sessions (30d) | Key Signals |
|---|---|---|---|---|---|---|---|
| FN-1 | CUST00727 | 0.048 | 8 | 4 | ₹2,696 | 10 | Very recent buyer, high frequency, high spend — no warning signs |
| FN-2 | CUST02096 | 0.050 | 5 | 2 | ₹1,425 | 9 | Ordered just 5 days before snapshot, strong web activity |
| FN-3 | CUST01700 | 0.071 | 6 | 2 | ₹2,045 | 14 | Most sessions of all FNs (14), ordered 6 days ago |
| FN-4 | CUST00188 | 0.091 | 29 | 2 | ₹1,880 | 11 | Gold loyalty tier, 1 open ticket — model gave high confidence of retention |
| FN-5 | CUST01626 | 0.102 | 28 | 3 | ₹2,085 | 6 | Silver tier, moderate engagement, 3 orders — looks stable |

### Why the Model Missed FNs

**Pattern 1 — Silent churners with strong recent signals (FN-1, FN-2, FN-3):**
Customers who ordered within the last 5–8 days before the snapshot. The model — correctly interpreting low recency as healthy — gives them near-zero churn probability. However, these customers must have encountered an issue (product dissatisfaction, competitor offer, life event) immediately after the snapshot that no behavioral signal could predict. This is a **fundamental limitation** of snapshot-based models.

**Pattern 2 — High-value customers with hidden dissatisfaction (FN-4, FN-5):**
CUST00188 is a Gold-tier customer with 11 active sessions and an open support ticket. The model saw the high engagement and loyalty tier and predicted retention. However, the open ticket (which may indicate an unresolved issue) was not weighted heavily enough. CUST01626 is a 3-order Silver customer who appears stable but silently churned — possibly switched to a competitor without any behavioral warning.

**Additional FN Cases:**

| # | Customer ID | Churn Prob | Recency | Spend | Why Missed |
|---|---|---|---|---|---|
| FN-6 | CUST00850 | 0.124 | 7 | ₹2,278 | 50% return rate and 2 tickets — model underweighted these complaints |
| FN-7 | CUST00157 | 0.150 | 0 | ₹377 | Ordered on snapshot day itself; model could not predict post-snapshot exit |
| FN-8 | CUST00337 | 0.157 | 7 | ₹1,888 | Moderate engagement, no obvious distress signals |
| FN-9 | CUST01713 | 0.185 | 41 | ₹3,852 | Highest spend of all FNs, 5 orders — model very confident in retention |
| FN-10 | CUST01878 | 0.228 | 22 | ₹314 | Low spend, 1 order, but high rating (5.0) and 4 sessions confused the model |

**Business Risk of FNs:**
The 30 FNs in the test set represent customers who churned without any outreach. Assuming an average customer LTV contribution of ₹1,500–₹2,500 over 6 months and a retention campaign success rate of ~20%, the expected value of each missed intervention is approximately:
> ₹2,000 × 20% = **₹400 per missed customer × 30 = ₹12,000 in recoverable revenue lost per cohort**

This is roughly **11× the cost of the FP waste**, reinforcing that minimizing FNs is the priority.

---

## Key Observations

1. **Recency is a double-edged signal.** Very recent purchasers (recency < 10 days) are consistently scored as "safe" even when they silently churn. This is the model's most structurally blind spot.

2. **High-frequency, high-spend customers churn silently.** FN-9 (CUST01713) had 5 orders and ₹3,852 spend — among the highest-value in the validation set — and was missed. This suggests a need for a separate high-value customer sub-model.

3. **Support ticket signals are underused.** Multiple FN customers had open or recent tickets (FN-4, FN-6, FN-8). Enriching ticket features with resolution outcome and sentiment could improve coverage.

4. **FP customers share a consistent profile:** high recency (100–220 days), very few orders (1–2), minimal web activity, no loyalty tier. These are genuinely ambiguous customers and the model's caution is rational.

---

## Recommendations

1. **Lower threshold for top-20% spending customers** (monetary_180d > ₹2,000) to 0.30, reducing FN risk for high-value segments.
2. **Add a "days since last ticket resolved" feature** — unresolved or recently reopened tickets are a strong silent churn signal.
3. **Create a "new/thin-history" sub-model** for customers with fewer than 3 orders — current model is poorly calibrated for this group.
4. **Flag customers with recency < 14 days for human review** — model cannot reliably score them; a CS team check-in is more effective than an automated prediction.
5. **Schedule monthly error reviews** comparing model predictions against realised churn outcomes to catch concept drift.
