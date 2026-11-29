
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image
img = cv2.imread('Love.jpg', 0)

if img is None:
    raise FileNotFoundError("Image not found!")

# 1. Simple Binary Thresholding
T = 127

_, binary = cv2.threshold(
    img, T, 255, cv2.THRESH_BINARY
)

# 2. Adaptive Thresholding
adaptive = cv2.adaptiveThreshold(
    img,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,
    2
)

# 3. Otsu's Thresholding
otsu_value, otsu = cv2.threshold(
    img,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Display results
images = [
    img,
    binary,
    adaptive,
    otsu
]

titles = [
    'Original Grayscale Image',
    'Simple Binary Thresholding',
    'Adaptive Thresholding',
    'Otsu Thresholding'
]

plt.figure(figsize=(12, 8))

for i in range(4):
    plt.subplot(2, 2, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()

print("Simple Threshold Value:", T)
print("Otsu Threshold Value:", otsu_value)
