import cv2
import numpy as np
import os

def preprocess_image(image_path):
    if not os.path.exists(image_path):
        print("Error: File does not exist.")
        return None
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not load image.")
        return None
    image = cv2.resize(image, (224, 224))
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
    _, threshold_image = cv2.threshold(blurred_image, 127, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(threshold_image, 100, 200)
    return edges

image_path = "imgleaf.jpg"
edges_image = preprocess_image(image_path)
if edges_image is not None:
    cv2.imshow("Leaf Disease Edges", edges_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No image to show.")
