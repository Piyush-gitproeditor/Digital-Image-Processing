import cv2
import numpy as np
import matplotlib.pyplot as plt

gray = cv2.imread('Love.jpg',0)

low=100
high=180

slice_no_bg= np.zeros_like(gray)
slice_no_bg[(gray>=low) & (gray<=high)]=255

slice_bg= gray.copy()
slice_bg[(gray>=low) & (gray<=high)]=255

titles = [
    'Original Grayscale',
    f'Without Background [{low}-{high}]',
    f'With Background [{low}-{high}]'
]
images = [gray, slice_no_bg, slice_bg]

plt.figure(figsize=(12, 4))
for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()