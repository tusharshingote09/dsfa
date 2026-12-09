!pip install -q gdal numpy scikit-learn matplotlib
import numpy as np
from osgeo import gdal
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

ds = gdal.Open("pic.tiff")
bands = [ds.GetRasterBand(i).ReadAsArray() for i in range(1, ds.RasterCount + 1)]
img = np.stack(bands, axis=-1)
r, c, b = img.shape
px = img.reshape(-1, b)
rng = np.random.default_rng(42)
idx = rng.choice(px.shape[0], size=min(1500, px.shape[0]), replace=False)
y_tr = rng.integers(0, 3, size=len(idx))
clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1).fit(px[idx], y_tr)
pred_map = clf.predict(px).reshape(r, c)
plt.imshow(pred_map, cmap="viridis")
plt.colorbar(label="Class")
plt.axis("off")
plt.show()
