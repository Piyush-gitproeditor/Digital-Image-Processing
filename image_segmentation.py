
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('Love.jpg', 0)

if img is None:
    raise FileNotFoundError("Image not found!")

# Reduce noise
smooth = cv2.GaussianBlur(img, (3, 3), 0)


# Function for adaptive thresholding
def detect_features(response, percentile=99.5):

    response = np.abs(response)

    # Calculate threshold automatically
    threshold = np.percentile(
        response, percentile
    )

    # Apply threshold
    result = np.zeros(response.shape, dtype=np.uint8)

    result[response >= threshold] = 255

    return result


# --------------------------------
# 1. POINT DETECTION
# --------------------------------

point_kernel = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
], dtype=np.float32)

point_response = cv2.filter2D(
    smooth, cv2.CV_32F, point_kernel
)

point_detected = detect_features(
    point_response, 99.7
)


# --------------------------------
# 2. LINE DETECTION
# --------------------------------

# Horizontal
horizontal_kernel = np.array([
    [-1, -1, -1],
    [ 2,  2,  2],
    [-1, -1, -1]
], dtype=np.float32)

# Vertical
vertical_kernel = np.array([
    [-1,  2, -1],
    [-1,  2, -1],
    [-1,  2, -1]
], dtype=np.float32)

# +45 degree
diagonal1_kernel = np.array([
    [-1, -1,  2],
    [-1,  2, -1],
    [ 2, -1, -1]
], dtype=np.float32)

# -45 degree
diagonal2_kernel = np.array([
    [ 2, -1, -1],
    [-1,  2, -1],
    [-1, -1,  2]
], dtype=np.float32)


def line_detection(image, kernel):

    response = cv2.filter2D(
        image, cv2.CV_32F, kernel
    )

    return detect_features(response, 99.5)


horizontal = line_detection(
    smooth, horizontal_kernel
)

vertical = line_detection(
    smooth, vertical_kernel
)

diagonal1 = line_detection(
    smooth, diagonal1_kernel
)

diagonal2 = line_detection(
    smooth, diagonal2_kernel
)


# --------------------------------
# 3. EDGE DETECTION
# --------------------------------

edges = cv2.Canny(smooth, 50, 150)


# --------------------------------
# DISPLAY RESULTS
# --------------------------------

images = [
    img,
    point_detected,
    horizontal,
    vertical,
    diagonal1,
    diagonal2,
    edges
]

titles = [
    'Original Image',
    'Point Detection',
    'Horizontal Lines',
    'Vertical Lines',
    '+45 Degree Lines',
    '-45 Degree Lines',
    'Edge Detection'
]

plt.figure(figsize=(15, 9))

for i in range(7):

    plt.subplot(2, 4, i + 1)

    plt.imshow(images[i], cmap='gray',
               vmin=0, vmax=255)

    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()
