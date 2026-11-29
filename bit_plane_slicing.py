
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image
img = cv2.imread('Love.jpg', 0)

if img is None:
    raise FileNotFoundError("Image not found!")

# Create figure
plt.figure(figsize=(12, 9))

# Display original image
plt.subplot(3, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

# Extract and display 8 bit planes
for i in range(8):

    # Extract individual bit plane
    bit_plane = (img >> i) & 1

    # Convert binary values into 0 and 255
    bit_plane = bit_plane * 255

    # Display bit plane
    plt.subplot(3, 3, i + 2)
    plt.imshow(bit_plane, cmap='gray')
    plt.title('Bit Plane ' + str(i))
    plt.axis('off')

plt.tight_layout()
plt.show()
