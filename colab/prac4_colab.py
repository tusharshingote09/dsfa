!pip install -q rasterio opencv-python-headless numpy matplotlib
import numpy as np
import rasterio
import cv2
import matplotlib.pyplot as plt

with rasterio.open("prac4img.tiff") as s_red:
    red = s_red.read(1).astype(np.float32)
with rasterio.open("img3.tiff") as s_nir:
    nir = s_nir.read(1).astype(np.float32)
if red.shape != nir.shape:
    nir = cv2.resize(nir, (red.shape[1], red.shape[0]), interpolation=cv2.INTER_LINEAR)
ndvi = np.nan_to_num((nir - red) / (nir + red + 1e-6), nan=0.0)
plt.imshow(ndvi, cmap="YlGn")
plt.colorbar(label="NDVI")
plt.axis("off")
plt.show()
healthy = (ndvi > 0.4).astype(np.uint8)
poor = (ndvi < 0.1).astype(np.uint8)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(healthy, cmap="Greens")
ax[0].set_title("Healthy")
ax[1].imshow(poor, cmap="Reds")
ax[1].set_title("Poor")
plt.show()
vis = cv2.cvtColor(cv2.normalize(ndvi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLOR_GRAY2BGR)
cnts, _ = cv2.findContours(healthy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
