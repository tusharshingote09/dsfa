import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error

data = pd.read_csv('C:/Users/TUSHAR/Downloads/DS_for_Agri/W_Data.csv', parse_dates=['Date'], dayfirst=True, index_col='Date')
print(data.head())

if not isinstance(data.index, pd.DatetimeIndex):
    data.index = pd.to_datetime(data.index, dayfirst=True)

data = data.asfreq('D')
data = data['Temperature']

if data.isnull().any():
    print("Missing values found in the dataset. Filling missing values.")
    data = data.ffill()

plt.figure(figsize=(10, 6))
plt.plot(data)
plt.title('Historical Weather Data (Temperature)')
plt.xlabel('Date')
plt.ylabel('Temperature')
plt.show()

plot_pacf(data)
plt.show()

train_size = int(len(data) * 0.8)
train, test = data[:train_size], data[train_size:]

model = ARIMA(train, order=(5, 1, 0))  # ARIMA(p, d, q) where p=5, d=1, q=0
model_fit = model.fit()
print(model_fit.summary())

forecast_steps = len(test)
forecast = model_fit.forecast(steps=forecast_steps)

# Plot actual vs forecasted data
plt.figure(figsize=(10, 6))
plt.plot(train.index, train, label='Training Data')
plt.plot(test.index, test, label='Test Data', color='orange')
plt.plot(test.index, forecast, label='Forecasted Data', color='red')
plt.title('Weather Forecast (ARIMA Model)')
plt.xlabel('Date')
plt.ylabel('Temperature')
plt.legend()
plt.show()

rmse = np.sqrt(mean_squared_error(test, forecast))
print(f"Root Mean Squared Error (RMSE): {rmse}")
