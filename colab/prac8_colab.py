!pip install -q opencv-python-headless numpy matplotlib
import cv2
import matplotlib.pyplot as plt

img = cv2.imread("imgleaf.jpg")
img = cv2.resize(img, (224, 224))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, th = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)
edges = cv2.Canny(th, 100, 200)
plt.imshow(edges, cmap="gray")
plt.axis("off")
plt.show()
