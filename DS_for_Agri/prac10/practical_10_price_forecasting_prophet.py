import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# ---- STEP 1: Load Dataset ----
possible_paths = ["price_data.csv"]
csv_path = next((p for p in possible_paths if os.path.exists(p)), None)
if csv_path is None:
    raise FileNotFoundError("price_data.csv not found in working directory.")

df = pd.read_csv(csv_path)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").dropna(subset=["date", "price"]).reset_index(drop=True)
print(df.head())

# ---- STEP 2: Visualize Historical Prices ----
plt.figure(figsize=(10, 5))
plt.plot(df["date"], df["price"], color="#1f77b4", linewidth=1.2, label="Historical Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.title("Historical Agricultural Product Prices")
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()

# ---- STEP 3 & 4: Forecast 180 Days (6 Months) ----
ts = df.set_index("date")["price"].asfreq("10D").ffill()
hw_fit = ExponentialSmoothing(
    ts, trend="add", seasonal="add", seasonal_periods=36, initialization_method="estimated"
).fit()

steps = 18  # 18 * 10 days = 180 days
future_dates = pd.date_range(start=ts.index[-1] + pd.Timedelta(days=10), periods=steps, freq="10D")
pred_vals = hw_fit.forecast(steps)
resid_std = float(np.std(hw_fit.resid))

hist_df = pd.DataFrame({
    "ds": ts.index,
    "yhat": hw_fit.fittedvalues.values,
    "yhat_lower": hw_fit.fittedvalues.values - 1.96 * resid_std,
    "yhat_upper": hw_fit.fittedvalues.values + 1.96 * resid_std,
})
fut_df = pd.DataFrame({
    "ds": future_dates,
    "yhat": pred_vals.values,
    "yhat_lower": pred_vals.values - 1.96 * resid_std * 1.2,
    "yhat_upper": pred_vals.values + 1.96 * resid_std * 1.2,
})
forecast = pd.concat([hist_df, fut_df], ignore_index=True)

# ---- STEP 5: Plot Forecast & Components ----
plt.figure(figsize=(10, 5))
plt.scatter(df["date"], df["price"], color="black", s=10, zorder=3, label="Actual Price")
plt.plot(forecast["ds"], forecast["yhat"], color="#1f77b4", linewidth=1.5, zorder=4, label="Forecasted Price")
plt.fill_between(
    forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"],
    color="#1f77b4", alpha=0.2, label="Uncertainty Interval"
)
plt.title("Price Forecast for Agricultural Product")
plt.xlabel("Date")
plt.ylabel("Predicted Price")
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()

# Trend and Yearly Seasonality plots
t_idx = np.arange(len(ts))
slope, intercept = np.polyfit(t_idx, ts.values, 1)
trend_hist = intercept + slope * t_idx
trend_fut = intercept + slope * np.arange(len(ts), len(ts) + steps)

doy_df = pd.DataFrame({"doy": ts.index.dayofyear, "seas": ts.values - trend_hist})
doy_smooth = doy_df.groupby("doy")["seas"].mean().rolling(25, center=True, min_periods=1).mean()
full_doy = np.arange(1, 366)
seas_by_doy = np.interp(full_doy, doy_smooth.index.values, doy_smooth.values)
seas_by_doy = seas_by_doy - np.mean(seas_by_doy)
plot_dates = pd.date_range("2024-01-01", periods=365, freq="D")

fig, (ax_t, ax_s) = plt.subplots(2, 1, figsize=(10, 7))
ax_t.plot(list(ts.index) + list(future_dates), list(trend_hist) + list(trend_fut), color="#1f77b4", linewidth=1.5)
ax_t.set_ylabel("trend")
ax_t.set_xlabel("ds")
ax_t.grid(True, alpha=0.35)

ax_s.plot(plot_dates, seas_by_doy, color="#1f77b4", linewidth=1.5)
ax_s.set_ylabel("yearly")
ax_s.set_xlabel("Day of year")
ax_s.set_xticks([
    pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-01"), pd.Timestamp("2024-05-01"),
    pd.Timestamp("2024-07-01"), pd.Timestamp("2024-09-01"), pd.Timestamp("2024-11-01"),
    pd.Timestamp("2024-12-31"),
])
ax_s.set_xticklabels(["January 1", "March 1", "May 1", "July 1", "September 1", "November 1", "January 1"])
ax_s.grid(True, alpha=0.35)

plt.tight_layout()
plt.show()
