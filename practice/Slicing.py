import cv2
import numpy as np
import matplotlib.pyplot as plt


source = cv2.imread('study.jpg', 0)

equalized = cv2.equalizeHist(source)

x = np.arange(256)

target_hist = np.exp(-((x - 128) ** 2) / (2 * (40 ** 2)))

src_hist, _ = np.histogram(source.flatten(), 256, [0, 256])
src_cdf = src_hist.cumsum() / src_hist.sum()
target_cdf = target_hist.cumsum() / target_hist.sum()

lookup_table = np.zeros(256, dtype=np.uint8)
for i in range(256):
    lookup_table[i] = np.argmin(np.abs(target_cdf - src_cdf[i]))

specified = cv2.LUT(source, lookup_table)


imgs = [source, equalized, specified]
titles = ['Original', 'Equalized (Flat Target)', 'Specified (Bell-Curve Target)']

plt.figure(figsize=(12, 6))
for i in range(3):
    plt.subplot(2, 3, i + 1)
    plt.imshow(imgs[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
    
    plt.subplot(2, 3, i + 4)
    plt.hist(imgs[i].ravel(), 256, [0, 256], color='black')
    plt.xlim([0, 256])
    plt.title(f"{titles[i]} Hist")

plt.tight_layout()
plt.show()