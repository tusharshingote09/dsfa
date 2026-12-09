!pip install -q pandas numpy scikit-learn matplotlib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

df = pd.read_csv("crop_data_prac6.csv").dropna()
X = df[["temperature", "humidity", "rainfall", "sensor_data"]]
y = df["moisture_level"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
m = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_tr, y_tr)
yp = m.predict(X_te)
mse = mean_squared_error(y_te, yp)
print("MAE:", mean_absolute_error(y_te, yp), "MSE:", mse, "RMSE:", np.sqrt(mse))
plt.scatter(y_te, yp)
plt.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], "r")
plt.xlabel("True")
plt.ylabel("Predicted")
plt.show()
