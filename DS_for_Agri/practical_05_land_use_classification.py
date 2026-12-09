import numpy as np
from osgeo import gdal
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# Step 1: Load satellite image (GeoTIFF)
def load_image(image_path):
    dataset = gdal.Open(image_path)
    if dataset is None:
        raise FileNotFoundError("Image not found!")
    band_count = dataset.RasterCount
    bands = []
    for band_index in range(1, band_count + 1):
        band = dataset.GetRasterBand(band_index)
        bands.append(band.ReadAsArray())
    # Stack bands -> (rows, cols, bands)
    image_data = np.stack(bands, axis=-1)
    return image_data, dataset

# Step 2: Preprocess image for classification
def preprocess_image(image_data):
    rows, cols, bands = image_data.shape
    pixels = image_data.reshape(rows * cols, bands)
    return pixels

# Step 3: Load and preprocess image
image_path = "C:/Users/TUSHAR/Downloads/DS_for_Agri/pic.tiff"  # Replace with your GeoTIFF path
image_data, dataset = load_image(image_path)
pixels = preprocess_image(image_data)

# Step 4: Create training data (dummy example)
# Classes: 0 - Water, 1 - Urban, 2 - Vegetation
np.random.seed(42)
num_samples = 1500
X_train = pixels[np.random.choice(pixels.shape[0], num_samples, replace=False)]
y_train = np.random.randint(0, 3, size=num_samples)

# Step 5: Train Random Forest classifier
classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
classifier.fit(X_train, y_train)

# Step 6: Classify the entire image
predicted_labels = classifier.predict(pixels)
classified_image = predicted_labels.reshape(image_data.shape[0], image_data.shape[1])

# Step 7: Visualize classified image
plt.figure(figsize=(8, 6))
plt.imshow(classified_image, cmap="viridis")
plt.colorbar(label="Land Use Class")
plt.title("Land Use/Land Cover Classification")
plt.axis("off")
plt.show()
