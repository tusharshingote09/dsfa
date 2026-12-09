!pip install -q pandas scikit-learn seaborn matplotlib scipy
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from scipy.optimize import linprog
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("Irrigation_Data.csv").ffill()
df[["soil_moisture", "temperature", "humidity"]] = MinMaxScaler().fit_transform(df[["soil_moisture", "temperature", "humidity"]])
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.show()
X = df[["soil_moisture", "temperature", "humidity"]]
y = df["irrigation_required"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression().fit(X_tr, y_tr)
yp = lr.predict(X_te)
print("MSE:", mean_squared_error(y_te, yp))
opt = linprog([1, 1], A_ub=[[1, 0], [0, 1]], b_ub=[100, 100], bounds=[(0, None), (0, None)])
print("Optimal x:", opt.x)
plt.plot(y_te.values, label="True")
plt.plot(yp, label="Pred")
plt.legend()
plt.show()
