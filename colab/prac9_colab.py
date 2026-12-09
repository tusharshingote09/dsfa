!pip install -q pandas numpy matplotlib scipy openpyxl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

df = pd.read_excel("data.xlsx")
plt.scatter(df["longitude"], df["latitude"], c=df["yield_t_ha"], cmap="YlOrRd")
plt.colorbar(label="Yield")
plt.axis("equal")
plt.show()
lon, lat, yld = df["longitude"].values, df["latitude"].values, df["yield_t_ha"].values
gx, gy = np.meshgrid(np.linspace(lon.min(), lon.max(), 200), np.linspace(lat.min(), lat.max(), 200))
gz = griddata((lon, lat), yld, (gx, gy), method="linear")
plt.imshow(np.ma.masked_invalid(gz), origin="lower", extent=[lon.min(), lon.max(), lat.min(), lat.max()], cmap="YlOrRd")
plt.colorbar(label="Yield")
plt.show()
low, high = np.nanpercentile(yld, [33, 66])
cls = np.where(gz < low, 0, np.where(gz > high, 2, 1)).astype(float)
cls[np.isnan(gz)] = np.nan
plt.imshow(np.ma.masked_invalid(cls), origin="lower", extent=[lon.min(), lon.max(), lat.min(), lat.max()], cmap="RdYlGn")
plt.colorbar(label="Zone (0=Low,1=Med,2=High)")
plt.show()
