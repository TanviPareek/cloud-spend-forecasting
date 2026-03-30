"""
Generate synthetic but realistic cloud infrastructure cost data.
Mimics daily billing from a multi-cloud environment with:
- Strong weekly seasonality (lower weekend usage)
- Annual seasonality (higher during product launches / Q4)
- Upward trend (growing infra footprint)
- Component breakdown: compute, storage, networking, data_transfer
- Occasional anomalies (spot instance spikes, migration events)
"""
import numpy as np
import pandas as pd

np.random.seed(42)

# Date range: 2 years of daily data
dates = pd.date_range(start="2023-01-01", end="2024-12-31", freq="D")
n = len(dates)
t = np.arange(n)

# --- Trend: ~15% YoY growth ---
trend = 50000 + 35 * t  # starts ~$50K/day, grows ~$12K/year

# --- Weekly seasonality: weekends dip 20-30% ---
dow = np.array([d.dayofweek for d in dates])
weekly = np.where(dow < 5, 1.0, np.where(dow == 5, 0.78, 0.72))

# --- Annual seasonality: Q4 higher, Q1 lower ---
day_of_year = np.array([d.timetuple().tm_yday for d in dates])
annual = 1 + 0.08 * np.sin(2 * np.pi * (day_of_year - 60) / 365)  # peak around Nov

# --- Monthly billing cycle artifacts (end-of-month bumps) ---
dom = np.array([d.day for d in dates])
days_in_month = np.array([d.days_in_month for d in dates])
eom_bump = np.where(dom >= days_in_month - 2, 1.05, 1.0)

# --- Random noise ---
noise = np.random.normal(1.0, 0.04, n)

# --- Anomalies ---
anomalies = np.ones(n)
# Spot instance price spikes (random days)
spike_indices = np.random.choice(n, size=12, replace=False)
anomalies[spike_indices] = np.random.uniform(1.15, 1.35, 12)
# Migration event: sustained higher cost for 2 weeks in mid-2023
migration_start = 180
anomalies[migration_start:migration_start+14] *= 1.20

# --- Total daily cost ---
total_cost = trend * weekly * annual * eom_bump * noise * anomalies

# --- Break into components ---
# Compute: 55-65% of total
compute_frac = 0.60 + 0.03 * np.sin(2 * np.pi * t / 365) + np.random.normal(0, 0.015, n)
compute_cost = total_cost * np.clip(compute_frac, 0.52, 0.68)

# Storage: 15-20%, slowly growing share
storage_frac = 0.16 + 0.00005 * t + np.random.normal(0, 0.008, n)
storage_cost = total_cost * np.clip(storage_frac, 0.12, 0.24)

# Networking: 10-15%
network_frac = 0.12 + 0.01 * np.sin(2 * np.pi * (t + 90) / 365) + np.random.normal(0, 0.01, n)
network_cost = total_cost * np.clip(network_frac, 0.08, 0.18)

# Data transfer: remainder
data_transfer_cost = total_cost - compute_cost - storage_cost - network_cost
data_transfer_cost = np.maximum(data_transfer_cost, total_cost * 0.05)

# Recalculate total to be consistent
total_cost = compute_cost + storage_cost + network_cost + data_transfer_cost

# --- Build DataFrame ---
df = pd.DataFrame({
    "date": dates,
    "total_daily_cost": np.round(total_cost, 2),
    "compute_cost": np.round(compute_cost, 2),
    "storage_cost": np.round(storage_cost, 2),
    "networking_cost": np.round(network_cost, 2),
    "data_transfer_cost": np.round(data_transfer_cost, 2),
    "day_of_week": dow,
    "is_weekend": (dow >= 5).astype(int),
    "month": np.array([d.month for d in dates]),
    "quarter": np.array([d.quarter for d in dates]),
    "gpu_hours_consumed": np.round(
        (compute_cost / np.random.uniform(2.8, 3.5, n)) + np.random.normal(0, 200, n), 0
    ),
    "api_requests_millions": np.round(
        total_cost / np.random.uniform(45, 65, n) + np.random.normal(0, 15, n), 1
    ),
    "active_instances": np.round(
        800 + 0.4 * t + np.random.normal(0, 30, n) + (dow < 5) * 80, 0
    ).astype(int),
})

# Ensure no negative values
for col in ["gpu_hours_consumed", "api_requests_millions", "active_instances"]:
    df[col] = df[col].clip(lower=1)

# Derived unit costs
df["cost_per_gpu_hour"] = np.round(df["compute_cost"] / df["gpu_hours_consumed"], 4)
df["cost_per_million_requests"] = np.round(df["total_daily_cost"] / df["api_requests_millions"], 2)

df.to_csv("/home/claude/project/data/cloud_infra_costs.csv", index=False)
print(f"Generated {len(df)} rows, columns: {list(df.columns)}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Cost range: ${df['total_daily_cost'].min():,.0f} - ${df['total_daily_cost'].max():,.0f}")
