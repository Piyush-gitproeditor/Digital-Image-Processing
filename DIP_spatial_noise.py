
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image
img = cv2.imread('Love.jpg', 0)

if img is None:
    raise FileNotFoundError("Image not found!")

# 1. Gaussian Noise
gaussian_noise = np.random.normal(
    0, 40, img.shape
)
gaussian_img = np.clip(
    img + gaussian_noise, 0, 255
).astype(np.uint8)

# Apply Gaussian Filter
gaussian_filtered = cv2.GaussianBlur(
    gaussian_img, (5, 5), 0
)

# 2. Salt and Pepper Noise
sp_img = img.copy()

# Add salt noise
salt = np.random.random(img.shape) < 0.08
sp_img[salt] = 255

# Add pepper noise
pepper = np.random.random(img.shape) < 0.08
sp_img[pepper] = 0

# Apply Median Filter
sp_filtered = cv2.medianBlur(sp_img, 5)

# Display Results
images = [
    img, gaussian_img, gaussian_filtered,
    sp_img, sp_filtered,
    
]

titles = [
    'Original Image',
    'Gaussian Noise',
    'Gaussian Filtered',
    'Salt and Pepper Noise',
    'Median Filtered',
    
]

plt.figure(figsize=(16, 9))

for i in range(len(images)):
    plt.subplot(3, 3, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()
