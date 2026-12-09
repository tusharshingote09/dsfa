!pip install -q pandas matplotlib prophet
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

df = pd.read_csv("price_data.csv")
df["date"] = pd.to_datetime(df["date"])
plt.plot(df["date"], df["price"])
plt.title("Historical Price")
plt.show()
m = Prophet().fit(df.rename(columns={"date": "ds", "price": "y"}))
fc = m.predict(m.make_future_dataframe(periods=180))
m.plot(fc)
plt.show()
m.plot_components(fc)
plt.show()
