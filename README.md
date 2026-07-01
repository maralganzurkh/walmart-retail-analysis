# Walmart Retail Analysis

**Python data science project | SimpliLearn Microsoft AI Engineer Program**

An end-to-end retail sales analysis and forecasting project using Walmart store sales data, demonstrating pandas, numpy, scikit-learn, and statsmodels.

---

## What This Project Does

- Loads and cleans Walmart weekly store sales data with robust date parsing
- Identifies the store with maximum total sales and highest sales variability
- Analyses quarter-on-quarter growth across all stores (Q2 vs Q3 2012)
- Compares holiday vs non-holiday weekly sales performance
- Builds monthly and semester-level sales aggregations
- Trains and evaluates 3 linear regression forecasting models for Store 1

## Forecasting Models

| Model | Features | Purpose |
|---|---|---|
| Model A | Time index only | Baseline trend model |
| Model B | Time + exogenous variables (Temperature, Fuel Price, CPI, Unemployment, Holiday Flag) | Economic factors model |
| Model C | Model B + monthly dummy variables | Seasonality-adjusted model |

Models are evaluated on 2012 test data using MAE, RMSE, MAPE, and R² metrics.

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| pandas | Data loading, cleaning, aggregation |
| numpy | Numerical operations |
| matplotlib | Sales trend visualisations |
| scikit-learn | Linear regression models and metrics |
| statsmodels | OLS regression for model interpretability |

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/maralganzurkh/walmart-retail-analysis

# 2. Install dependencies
pip install pandas numpy matplotlib scikit-learn statsmodels

# 3. Place Walmart_Store_sales.csv in ~/Downloads (or update CSV_PATH in the script)

# 4. Run
python walmart_analysis_full.py
```

## Key Outputs

- Top performing store by total sales
- Store with highest sales variability (std dev)
- Stores with strongest Q3 2012 quarter-on-quarter growth
- Holiday weeks that outperformed the non-holiday mean
- Store 1 forecast accuracy metrics for all three models
- OLS regression summary for model interpretability

---

*Project completed as part of the Microsoft AI Engineer Program — SimpliLearn (2026)*  
*Author: Maral-Od Ganzurkh | [maralganzurkh.com](https://maralganzurkh.com)*
