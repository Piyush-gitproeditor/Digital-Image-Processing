import cv2
import numpy as np
import matplotlib.pyplot as plt


gray = cv2.imread('study.jpg', 0)


low_thresh = 100
high_thresh = 180

slice_no_bg = np.zeros_like(gray)
slice_no_bg[(gray >= low_thresh) & (gray <= high_thresh)] = 255

slice_with_bg = gray.copy()
slice_with_bg[(gray >= low_thresh) & (gray <= high_thresh)] = 255


titles = [
    'Original Grayscale',
    f'Without Background [{low_thresh}-{high_thresh}]',
    f'With Background [{low_thresh}-{high_thresh}]'
]
images = [gray, slice_no_bg, slice_with_bg]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()