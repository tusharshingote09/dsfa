!pip install -q requests beautifulsoup4 pandas numpy scikit-learn matplotlib seaborn
import requests
from bs4 import BeautifulSoup
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

r = requests.get("https://agriculturedata.github.io/weather_soil_crop/", timeout=15)
r.raise_for_status()
rows = BeautifulSoup(r.content, "html.parser").find_all("tr")
data = [[c.get_text(strip=True) for c in tr.find_all(["td", "th"])] for tr in rows]
data = [x[:3] for x in data if len(x) >= 3]
df = pd.DataFrame(data, columns=["Weather", "Soil", "Crop_Yield"])
df["Crop_Yield"] = pd.to_numeric(df["Crop_Yield"], errors="coerce").fillna(0)
q1, q3 = df["Crop_Yield"].quantile([0.25, 0.75])
iqr = q3 - q1
df = df[(df["Crop_Yield"] >= q1 - 1.5*iqr) & (df["Crop_Yield"] <= q3 + 1.5*iqr)].copy()
df["Norm_Yield"] = MinMaxScaler().fit_transform(df[["Crop_Yield"]])
print(df.head(), "\n", df.describe())
df["Crop_Yield"].hist(bins=5)
plt.title("Crop Yield")
plt.show()
df["Crop_Yield"].plot(title="Yield Trend")
plt.show()
