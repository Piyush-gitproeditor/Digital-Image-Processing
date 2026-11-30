
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read input image
img = cv2.imread('Love.jpg', 0)

if img is None:
    raise FileNotFoundError("Image not found!")

# Convert grayscale image into binary image
_, binary = cv2.threshold(
    img, 127, 255, cv2.THRESH_BINARY
)

# Create structuring element (kernel)
kernel = np.ones((5, 5), np.uint8)

# 1. Erosion
erosion = cv2.erode(
    binary, kernel, iterations=1
)

# 2. Dilation
dilation = cv2.dilate(
    binary, kernel, iterations=1
)

# 3. Opening (Erosion followed by Dilation)
opening = cv2.morphologyEx(
    binary, cv2.MORPH_OPEN, kernel
)

# 4. Closing (Dilation followed by Erosion)
closing = cv2.morphologyEx(
    binary, cv2.MORPH_CLOSE, kernel
)

# Display results
images = [
    img,
    binary,
    erosion,
    dilation,
    opening,
    closing
]

titles = [
    'Original Image',
    'Binary Image',
    'Erosion',
    'Dilation',
    'Opening',
    'Closing'
]

plt.figure(figsize=(12, 8))

for i in range(len(images)):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()
