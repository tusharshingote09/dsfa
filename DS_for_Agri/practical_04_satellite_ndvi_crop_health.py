import numpy as np
import rasterio
import cv2
import matplotlib.pyplot as plt

band4_path = "C:/Users/TUSHAR/Downloads/DS_for_Agri/prac4img.tiff"  # Red band
band8_path = "C:/Users/TUSHAR/Downloads/DS_for_Agri/img3.tiff"      # NIR band

# 1. Read Red and NIR bands
with rasterio.open(band4_path) as src_red:
    red = src_red.read(1).astype(np.float32)
    profile = src_red.profile

with rasterio.open(band8_path) as src_nir:
    nir = src_nir.read(1).astype(np.float32)

if red.shape != nir.shape:
    print(f"Warning: Red band shape {red.shape} and NIR band shape {nir.shape} differ. Resizing NIR to match Red.")
    new_width, new_height = red.shape[1], red.shape[0]
    nir = cv2.resize(nir, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

# 2. Compute NDVI = (NIR - Red) / (NIR + Red)
with np.errstate(divide='ignore', invalid='ignore'):
    ndvi = (nir - red) / (nir + red)
ndvi = np.nan_to_num(ndvi, nan=0.0, posinf=0.0, neginf=0.0)

# Visualize NDVI
plt.figure()
plt.imshow(ndvi, cmap='YlGn')
plt.colorbar(label="NDVI")
plt.title("NDVI Map")
plt.axis("off")
plt.show()

# 3. Classify NDVI into crop-health classes
healthy_threshold = 0.6  # NDVI > 0.6 = healthy vegetation
poor_threshold = 0.2     # NDVI < 0.2 = poor/no vegetation

healthy_mask = np.where(ndvi > healthy_threshold, 1, 0).astype(np.uint8)
poor_mask = np.where(ndvi < poor_threshold, 1, 0).astype(np.uint8)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(healthy_mask, cmap='Greens')
plt.title("Healthy Crops Mask")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(poor_mask, cmap='Reds')
plt.title("Poor Crops Mask")
plt.axis("off")
plt.tight_layout()
plt.show()

contour_result = cv2.findContours(healthy_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = contour_result[0] if len(contour_result) == 2 else contour_result[1]

ndvi_norm = cv2.normalize(ndvi, None, 0, 255, cv2.NORM_MINMAX)
ndvi_8bit = ndvi_norm.astype(np.uint8)
ndvi_bgr = cv2.cvtColor(ndvi_8bit, cv2.COLOR_GRAY2BGR)

# Draw contours in green
cv2.drawContours(ndvi_bgr, contours, -1, (0, 255, 0), 2)
plt.figure()
plt.imshow(cv2.cvtColor(ndvi_bgr, cv2.COLOR_BGR2RGB))
plt.title("Healthy Crop Contours on NDVI")
plt.axis("off")
plt.show()
