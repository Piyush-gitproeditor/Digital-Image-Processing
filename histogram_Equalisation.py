import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('Love.jpg', 0)
reference = cv2.imread('study.jpg', 0)

equalized = cv2.equalizeHist(img)
def hist_match(src, ref):
    src_hist,_=np.histogram(src.flatten(),256,[0,256])
    ref_hist,_=np.histogram(ref.flatten(),256,[0,256])

    src_cdf=src_hist.cumsum() / src_hist.sum()
    ref_cdf=ref_hist.cumsum() / ref_hist.sum()

    lookup_table=np.zeros(256, dtype=np.uint8)
    for i in range (256):
        diff=np.abs(ref_cdf - src_cdf[i])
        lookup_table[i]= np.argmin(diff)
    return cv2.LUT(src, lookup_table)
matched= hist_match(img, reference)


imgs = [img, equalized, matched]
titles = ['Original', 'Histogram Equalized', 'Histogram Matched']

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













