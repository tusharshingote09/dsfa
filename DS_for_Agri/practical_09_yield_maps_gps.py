# Step 1: Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.interpolate import griddata
from scipy.spatial import QhullError

# Step 2: Load Excel dataset

df = pd.read_excel("data.xlsx")

print("Columns Detected:")
print(df.columns.tolist())

# Step 3: Preprocess GPS and yield data

required_columns = ["longitude", "latitude", "yield_t_ha"]

for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=required_columns)

# Average yield for duplicate GPS locations
df = df.groupby(["longitude", "latitude"], as_index=False)["yield_t_ha"].mean()

if len(df) < 3:
    raise ValueError("At least three unique GPS locations are required.")

# Step 4: Extract longitude, latitude and yield

lon = df["longitude"].values
lat = df["latitude"].values
yld = df["yield_t_ha"].values

# Step 5: Plot GPS yield points

plt.figure(figsize=(6, 6))
sc = plt.scatter(lon, lat, c=yld, s=12, cmap="YlOrRd")
plt.colorbar(sc, label="Yield (t/ha)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("GPS Yield Points")
plt.axis("equal")
plt.show()

# Step 6: Create interpolation grid

nx, ny = 200, 200
lon_min, lon_max = lon.min(), lon.max()
lat_min, lat_max = lat.min(), lat.max()

grid_lon = np.linspace(lon_min, lon_max, nx)
grid_lat = np.linspace(lat_min, lat_max, ny)
grid_X, grid_Y = np.meshgrid(grid_lon, grid_lat)

# Step 7: Interpolate yield data
# IMPORTANT: Do NOT fill NaNs with nearest. Keep NaNs outside convex hull.

try:
    grid_yield = griddata(
        (lon, lat),
        yld,
        (grid_X, grid_Y),
        method="linear"
    )
except QhullError:
    print("Linear interpolation is not possible. Using nearest method.")
    grid_yield = griddata(
        (lon, lat),
        yld,
        (grid_X, grid_Y),
        method="nearest"
    )

# Step 8: Display interpolated yield map with convex-hull shape

plt.figure(figsize=(7, 6))
im = plt.imshow(
    np.ma.masked_invalid(grid_yield),   # <-- this keeps outside white
    origin="lower",
    extent=[lon_min, lon_max, lat_min, lat_max],
    cmap="YlOrRd",
    aspect="equal"
)
plt.colorbar(im, label="Yield (t/ha)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Yield Map (Interpolated)")
plt.show()

# Step 9: Classify yield into Low, Medium and High zones

low_thr = np.nanpercentile(yld, 33)
high_thr = np.nanpercentile(yld, 66)

yield_class = np.full(grid_yield.shape, np.nan)
valid = np.isfinite(grid_yield)

yield_class[valid & (grid_yield < low_thr)] = 0
yield_class[valid & (grid_yield >= low_thr) & (grid_yield <= high_thr)] = 1
yield_class[valid & (grid_yield > high_thr)] = 2

# Step 10: Display classified yield zones with same convex-hull shape

plt.figure(figsize=(7, 6))
im = plt.imshow(
    np.ma.masked_invalid(yield_class),  # <-- keeps outside white
    origin="lower",
    extent=[lon_min, lon_max, lat_min, lat_max],
    cmap="RdYlGn",
    aspect="equal",
    vmin=0,
    vmax=2
)
cbar = plt.colorbar(im, ticks=[0, 1, 2])
cbar.ax.set_yticklabels(["Low", "Medium", "High"])
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Yield Zones (Low / Medium / High)")
plt.show()
