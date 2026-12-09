!pip install -q pandas numpy scikit-learn xgboost matplotlib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import matplotlib.pyplot as plt

df = pd.read_csv("crop_data_prac3.csv").dropna().copy()
for col in df.select_dtypes(include="object").columns:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))
X = df.drop(columns=["yield"])
y = df["yield"]
X_sc = StandardScaler().fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y, test_size=0.2, random_state=42)
m = xgb.XGBRegressor(n_estimators=50, learning_rate=0.1, max_depth=4, random_state=42)
m.fit(X_tr, y_tr)
yp = m.predict(X_te)
print("R2:", r2_score(y_te, yp), "MSE:", mean_squared_error(y_te, yp))
plt.scatter(y_te, yp)
plt.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], "r")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()
