import cv2
import numpy as np
import matplotlib.pyplot as plt

img= cv2.imread('Love.jpg',0)

img_float= img.astype(np.float64)
# image negative 
negative= 255-img

# Log Transformation  
c=255/ np.log(1+np.max(img_float))
log_transformed= c*np.log(1+ img_float)
log_transformed= np.array(log_transformed, dtype=np.uint8)

# Power law Gamma Transformation 
gamma_bright= np.array(255*((img_float)/255)**0.4, dtype=np.uint8)
gamma_dark= np.array(255*((img_float)/255)**2.5, dtype=np.uint8)

titles=['Original GrayScale','image negative','Log transformation','gamma transformation(bright)','gamma transformation(dark)']

images=[img, negative,log_transformed,gamma_bright, gamma_dark]

plt.figure(figsize=(10,8))

for i in range(len(images)):
    plt.subplot(2,3,i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()


