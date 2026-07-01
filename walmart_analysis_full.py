#!/usr/bin/env python3
"""
Walmart Retail Analysis - End-to-End Script
- Reads CSV from ~/Downloads/Walmart_Store_sales.csv (change path if needed)
- Computes basic statistics & sales views
- Builds simple linear models for Store 1 (time-only, time+exog, time+exog+month)
- Prints metrics and insights to console
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

# Optional plotting (uncomment plot section at bottom to show figures)
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import statsmodels.api as sm


# -------------------------------
# 0) CONFIG
# -------------------------------
# Default: look in Downloads as per your setup. Change if your CSV is elsewhere.
CSV_PATH = os.path.expanduser("~/Downloads/Walmart_Store_sales.csv")
# If you moved the file to the same folder as this script, you can set CSV_PATH = "Walmart_Store_sales.csv"


# -------------------------------
# 1) LOAD DATA (robust date parsing)
# -------------------------------
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"Could not find CSV at: {CSV_PATH}\n"
                            f"Please move the file there or update CSV_PATH at the top of this script.")

df = pd.read_csv(CSV_PATH)

# Force datetime parsing with safeguards
df['Date'] = pd.to_datetime(df['Date'].astype(str).str.strip(), errors='coerce', infer_datetime_format=True)

# Fallback explicit format if any failed
if df['Date'].isna().any():
    fallback = pd.to_datetime(df['Date'].astype(str).str.strip(), format='%Y-%m-%d', errors='coerce')
    df.loc[df['Date'].isna(), 'Date'] = fallback[df['Date'].isna()]

bad_rows = df['Date'].isna().sum()
if bad_rows > 0:
    print(f"Warning: {bad_rows} rows had unparseable dates and will be dropped.")
    df = df.dropna(subset=['Date'])

# Sort & basic types
if 'Store' in df.columns:
    df['Store'] = df['Store'].astype(int)
df = df.sort_values(['Date', 'Store']).reset_index(drop=True)

# Derived columns
df['Year'] = df['Date'].dt.year
df['Quarter'] = df['Date'].dt.quarter
df['Month'] = df['Date'].dt.month


# -------------------------------
# 2) BASIC STATISTICS
# -------------------------------
print("\n===== BASIC STATISTICS =====")

# 2.1 Store with maximum total sales
total_sales_per_store = df.groupby('Store')['Weekly_Sales'].sum().sort_values(ascending=False)
top_store = int(total_sales_per_store.index[0])
top_store_total = float(total_sales_per_store.iloc[0])
print(f"[Max total sales] Store {top_store}  Total Sales = {top_store_total:,.2f}")

# 2.2 Store with maximum std dev; coefficient of variation
stats_per_store = df.groupby('Store')['Weekly_Sales'].agg(['mean','std']).sort_values('std', ascending=False)
max_std_store = int(stats_per_store.index[0])
max_std = float(stats_per_store.iloc[0]['std'])
max_mean = float(stats_per_store.iloc[0]['mean'])
cv = max_std / max_mean if max_mean != 0 else np.nan
print(f"[Max std dev] Store {max_std_store}  std={max_std:,.2f}  mean={max_mean:,.2f}  CV={cv:.3f}")

# 2.3 QoQ growth from Q2 to Q3 in 2012
q2_2012 = df[(df['Year']==2012) & (df['Quarter']==2)].groupby('Store')['Weekly_Sales'].sum()
q3_2012 = df[(df['Year']==2012) & (df['Quarter']==3)].groupby('Store')['Weekly_Sales'].sum()
qoq_growth = ((q3_2012 - q2_2012) / q2_2012 * 100).replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
print("\n[QoQ Growth Q3 2012 vs Q2 2012] (top 10):")
print(qoq_growth.head(10).round(2))

# Define "good" growth as positive and >= median of positive growers
pos_grow = qoq_growth[qoq_growth > 0]
if not pos_grow.empty:
    threshold = pos_grow.median()
    good_growth = pos_grow[pos_grow >= threshold].sort_values(ascending=False)
    print("\n[Stores with 'good' QoQ growth in Q3 2012]:")
    print(good_growth.index.tolist())
else:
    print("\nNo positive QoQ growth stores in Q3 2012; showing least declines instead:")
    print(qoq_growth.head(5).round(2))

# 2.4 Holidays vs non-holiday mean (network-level)
weekly_total = df.groupby('Date', as_index=False).agg(total_sales=('Weekly_Sales','sum'),
                                                      Holiday_Flag=('Holiday_Flag','max'))
non_holiday_mean = weekly_total[weekly_total['Holiday_Flag']==0]['total_sales'].mean()

# Holiday dates of interest (limited by dataset range)
holiday_strs = [
    "2010-02-12","2011-02-11","2012-02-10","2013-02-08",  # Super Bowl
    "2010-09-10","2011-09-09","2012-09-07","2013-09-06",  # Labour Day
    "2010-11-26","2011-11-25","2012-11-23","2013-11-29",  # Thanksgiving
    "2010-12-31","2011-12-30","2012-12-28","2013-12-27"   # Christmas
]
holiday_dates = pd.to_datetime(holiday_strs, errors='coerce')
holiday_in_range = weekly_total[weekly_total['Date'].isin(holiday_dates)].copy()
holiday_in_range['above_nonholiday_mean'] = holiday_in_range['total_sales'] > non_holiday_mean

print("\n[Holiday weeks > mean non-holiday total sales]")
print(holiday_in_range[holiday_in_range['above_nonholiday_mean']].sort_values('Date'))

# 2.5 Monthly and Semester views
df['YearMonth'] = df['Date'].dt.to_period('M')
monthly_sales = df.groupby('YearMonth')['Weekly_Sales'].sum().sort_values(ascending=False)
print("\n[Top 5 months by total sales]")
print(monthly_sales.head(5))

df['Semester'] = np.where(df['Month'] <= 6, 'S1', 'S2')
semester_sales = df.groupby(['Year','Semester'])['Weekly_Sales'].sum().sort_values(ascending=False)
print("\n[Top semesters by total sales]")
print(semester_sales.head(5))


# -------------------------------
# 3) FORECASTING – STORE 1
# -------------------------------
print("\n===== STORE 1 FORECASTING (Linear Regression) =====")

store1 = df[df['Store']==1].copy()
store1 = store1.sort_values('Date')
store1['time_index'] = np.arange(1, len(store1)+1)  # 1..N
store1['Month'] = store1['Date'].dt.month

# Train <= 2011, Test = 2012
train = store1[store1['Date'] < pd.Timestamp('2012-01-01')].copy()
test = store1[store1['Date'] >= pd.Timestamp('2012-01-01')].copy()
y_train, y_test = train['Weekly_Sales'], test['Weekly_Sales']

def evaluate(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    # guard for division by zero in MAPE
    denom = y_true.replace(0, np.nan)
    mape = (np.abs((y_true - y_pred) / denom)).dropna().mean() * 100
    r2 = r2_score(y_true, y_pred)
    print(f"{label}: MAE={mae:,.0f}  RMSE={rmse:,.0f}  MAPE={mape:,.2f}%  R2={r2:.3f}")
    return {'MAE': mae, 'RMSE': rmse, 'MAPE_pct': mape, 'R2': r2}

# Model A: time only
X_train_A = train[['time_index']]
X_test_A  = test[['time_index']]
lrA = LinearRegression().fit(X_train_A, y_train)
predA = lrA.predict(X_test_A)

# Model B: time + exogenous
featuresB = ['time_index','Temperature','Fuel_Price','CPI','Unemployment','Holiday_Flag']
# Some datasets may have missing economic fields; fill if necessary
for col in featuresB:
    if col not in train.columns:
        train[col] = 0
        test[col] = 0
trainB = train[featuresB]
testB  = test[featuresB]
lrB = LinearRegression().fit(trainB, y_train)
predB = lrB.predict(testB)

# Model C: add month dummies (seasonality)
month_dummies_train = pd.get_dummies(train['Month'], prefix='M', drop_first=True)
month_dummies_test  = pd.get_dummies(test['Month'],  prefix='M', drop_first=True)
month_dummies_train, month_dummies_test = month_dummies_train.align(month_dummies_test, join='outer', axis=1, fill_value=0)

X_train_C = pd.concat([trainB.reset_index(drop=True), month_dummies_train.reset_index(drop=True)], axis=1)
X_test_C  = pd.concat([testB.reset_index(drop=True),  month_dummies_test.reset_index(drop=True)],  axis=1)
lrC = LinearRegression().fit(X_train_C, y_train)
predC = lrC.predict(X_test_C)

print("\n[Store 1 – 2012 Test Accuracy]")
evalA = evaluate(y_test, predA, "Model A (time only)")
evalB = evaluate(y_test, predB, "Model B (time + exog)")
evalC = evaluate(y_test, predC, "Model C (time + exog + month)")

# OLS for interpretability (on training set, Model C features)
X_sm = sm.add_constant(X_train_C.reset_index(drop=True))
ols = sm.OLS(y_train.reset_index(drop=True), X_sm).fit()
print("\n[OLS summary – Store 1, Model C features on train]")
print(ols.summary())


# -------------------------------
# 4) OPTIONAL PLOTS (uncomment to show)
# -------------------------------
# # Monthly total sales
# plt.figure()
# m_idx = monthly_sales.index.to_timestamp()
# plt.plot(m_idx, monthly_sales.loc[monthly_sales.index].values)
# plt.title("Total Monthly Sales (All Stores)")
# plt.xlabel("Month")
# plt.ylabel("Sales")
# plt.tight_layout()
# plt.show()
#
# # Store 1 – Actual vs Predicted (best model)
# test_dates = test['Date']
# plt.figure()
# plt.plot(test_dates, y_test, label="Actual")
# plt.plot(test_dates, predA, label="Pred A (best)")
# plt.title("Store 1: Actual vs Predicted")
# plt.xlabel("Date")
# plt.ylabel("Weekly Sales")
# plt.legend()
# plt.tight_layout()
# plt.show()
