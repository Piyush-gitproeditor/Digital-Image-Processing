import cv2
import numpy as np
import matplotlib.pyplot as plt

img= cv2.imread('Love.jpg')

img_RGB= cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_GRAY= cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

print("Image shape(Rows, columns)", img_RGB.shape)
print("Image size: ", img_RGB.size)
print("Image data: ", img_RGB.dtype)

print("\n the 5 X 5 Pixel matrix of the image from top left corner", img_GRAY[:5,:5])

print("RGB value at 100 X 100", img_RGB[100, 100])
modified_img= img_RGB.copy()
modified_img[50:150, 50:150]=[255,0,0]
resized_img= cv2.resize(img_RGB, (200,200))
print("resized image is :", resized_img.shape)

plt.figure(figsize=(5,8))

plt.subplot(2,2,1)
plt.imshow(img_RGB)
plt.title("Original image {img_RGB.shape[:2]}")
plt.axis('off')

plt.subplot(2,2,2)
plt.imshow(img_GRAY)
plt.title("Original image {img_GRAY.shape[:2]}")
plt.axis('off')

plt.subplot(2,2,3)
plt.imshow(modified_img)
plt.title("Original image {modified_img.shape[:2]}")
plt.axis('off')

plt.subplot(2,2,4)
plt.imshow(resized_img)
plt.title("Original image {resized_img.shape[:2]}")
plt.axis('off')

plt.tight_layout()
plt.show()