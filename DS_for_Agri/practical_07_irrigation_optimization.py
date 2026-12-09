import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from scipy.optimize import linprog

data = pd.read_csv('Irrigation_Data.csv')
print(data.isnull().sum())
data.ffill(inplace=True)

scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data[['soil_moisture', 'temperature', 'humidity']])

correlation_matrix = data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.show()

X = data[['soil_moisture', 'temperature', 'humidity']]
y = data['irrigation_required']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse}')

# Linear programming optimization
c = [1, 1]
A = [[1, 0], [0, 1]]
b = [100, 100]
x_bounds = (0, None)
y_bounds = (0, None)

result = linprog(c, A_ub=A, b_ub=b, bounds=[x_bounds, y_bounds])
print(result)

plt.plot(y_test.values, label="True Irrigation Needs")
plt.plot(y_pred, label="Predicted Irrigation Needs")
plt.legend()
plt.title("Irrigation Needs Prediction")
plt.show()
