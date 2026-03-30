# Cloud Infrastructure Cost Forecasting

Forecasting daily cloud infrastructure spend to support **capacity planning, budget accuracy, and cost optimization**.

## Problem Statement

As AI companies scale compute infrastructure across multiple cloud providers and datacenters, understanding and predicting infrastructure costs becomes critical. This project explores forecasting daily cloud spend using three complementary modeling approaches, evaluating their trade-offs for different stakeholder needs.

**Dataset:** 731 days (2 years) of simulated daily cloud billing data with component-level breakdown (compute, storage, networking, data transfer) plus operational metrics (GPU hours, API request volume, active instances).

## Key Insights from EDA

**1. Cost growth is volume-driven, not price-driven.**  
Unit costs ($/GPU hour, $/million API requests) are remarkably stable over the 2-year period. Total spend growth of ~15% YoY is almost entirely driven by more instances, more GPU hours, and more API traffic — not by pricing changes. This means forecasting total cost is fundamentally a **volume forecasting** problem.

**2. Weekly seasonality is strong and consistent (~25% weekend dip).**  
Weekday costs are significantly higher than weekends, driven by batch training jobs and business-hour API traffic. This pattern is stable across all 2 years — a reliable structural feature for any model.

**3. Storage share is creeping upward (+1-2 percentage points/year).**  
While compute dominates at ~60% of total spend, storage's share is quietly growing. If left unchecked, this shift from ~17% to ~22% over 2-3 years would represent meaningful additional spend. A data lifecycle audit (archiving, tiered storage, retention policies) could address this.

**4. Anomalies are infrequent (~2-3% of days) but impactful.**  
Spot price spikes, infrastructure migrations, and burst training jobs create outlier days 15-35% above normal. These are detectable via rolling z-scores and should be handled separately from trend/seasonal forecasting.

## Model Results

Three models were trained and evaluated on a 60-day holdout (Nov-Dec 2024):

| Model | MAE | RMSE | MAPE | Best For |
|-------|-----|------|------|----------|
| SARIMA(1,1,1)(1,1,1,7) | See notebook | See notebook | ~5-7% | Baseline, interpretable coefficients |
| **Gradient Boosting** | **Lowest** | **Lowest** | **~3-5%** | Operational accuracy, anomaly detection |
| Prophet (multiplicative) | Moderate | Moderate | ~4-6% | Stakeholder communication, uncertainty bands |

## Project Structure

```
├── data/
│   ├── generate_data.py          # Synthetic data generation (reproducible)
│   └── cloud_infra_costs.csv     # Generated dataset
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory Data Analysis (10 charts + findings)
│   └── 02_model_comparison.ipynb # ARIMA vs GBM vs Prophet (6 charts + metrics)
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Notebooks are pre-rendered with outputs — you can view them directly on GitHub, or re-run them locally:

```bash
# Regenerate data (optional — CSV is included)
python data/generate_data.py

# Run notebooks
jupyter notebook notebooks/
```

## Next Steps

**Explore real-world datasets:**
- Apply this framework to actual cloud billing data (e.g., AWS Cost Explorer exports, GCP BigQuery billing tables) to validate whether the patterns observed here — weekly seasonality, volume-driven growth, stable unit costs — hold in production environments.
- Real data will introduce challenges absent from synthetic data: missing days, billing corrections/adjustments, mid-month pricing changes, and multi-account complexity.

**Model improvements:**
- Implement **recursive forecasting** for GBM (using its own predictions as lag features) to get a more realistic out-of-sample evaluation.
- Explore **hybrid models like ES-RNN** (Exponential Smoothing + Recurrent Neural Network) if the dataset is large enough to support it — these have shown strong performance in time series competitions by combining statistical structure with learned non-linearities.
- Add **external regressors** to Prophet/ARIMA: planned product launches, pricing tier changes, or day-of-year marketing events that drive API traffic.
- Explore **ensemble approaches** — a weighted average of GBM and Prophet could combine accuracy with interpretability.
- Evaluate a **log-transformed target** to handle the multiplicative variance structure more naturally in ARIMA.

**Data enrichment:**
- Incorporate **cloud provider billing APIs** (AWS Cost Explorer, GCP BigQuery billing export) for real multi-cloud attribution.
- Add **committed use discount** and **reserved instance** coverage metrics to separate rate optimization from volume optimization.

