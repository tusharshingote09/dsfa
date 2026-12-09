!pip install -q pandas numpy matplotlib statsmodels scikit-learn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_pacf
from sklearn.metrics import mean_squared_error

df = pd.read_csv("W_Data.csv", parse_dates=["Date"], dayfirst=True, index_col="Date").asfreq("D")["Temperature"].ffill()
df.plot(title="Historical Temperature")
plt.show()
plot_pacf(df, lags=min(4, len(df)//2 - 1))
plt.show()
split = max(1, int(len(df) * 0.8))
train, test = df.iloc[:split], df.iloc[split:]
fit = ARIMA(train, order=(2, 1, 0)).fit()
pred = fit.forecast(steps=len(test))
if len(test) > 0:
    print("RMSE:", np.sqrt(mean_squared_error(test, pred)))
    plt.plot(train.index, train, label="Train")
    plt.plot(test.index, test, label="Test")
    plt.plot(test.index, pred, label="Forecast")
    plt.legend()
    plt.show()
