
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the original image
img = cv2.imread('Love.jpg', 0)

if img is None:
    raise FileNotFoundError("Image not found!")

# Normalize image between 0 and 1
img = img.astype(np.float32) / 255.0

# --------------------------------
# 1. CREATE MOTION BLUR KERNEL
# --------------------------------

def motion_kernel(size=15):

    kernel = np.zeros((size, size), dtype=np.float32)

    kernel[size // 2, :] = 1

    kernel = kernel / kernel.sum()

    return kernel

psf = motion_kernel(15)

# --------------------------------
# 2. APPLY MOTION BLUR
# --------------------------------

blurred = cv2.filter2D(
    img, -1, psf
)

# Add Gaussian noise
noise = np.random.normal(
    0, 0.01, img.shape
).astype(np.float32)

blurred = np.clip(
    blurred + noise, 0, 1
)

# --------------------------------
# 3. WIENER FILTERING
# --------------------------------

def wiener_filter(image, psf, K=0.002):

    rows, cols = image.shape

    # Pad PSF to image size
    psf_padded = np.zeros(
        (rows, cols), dtype=np.float32
    )

    kh, kw = psf.shape

    psf_padded[:kh, :kw] = psf

    # Shift kernel centre to origin
    psf_padded = np.roll(
        psf_padded, -(kh // 2), axis=0
    )

    psf_padded = np.roll(
        psf_padded, -(kw // 2), axis=1
    )

    # Fourier Transform
    H = np.fft.fft2(psf_padded)

    G = np.fft.fft2(image)

    # Wiener Filter
    H_conjugate = np.conj(H)

    F = (
        H_conjugate /
        (np.abs(H) ** 2 + K)
    ) * G

    # Inverse Fourier Transform
    restored = np.fft.ifft2(F)

    restored = np.real(restored)

    return np.clip(restored, 0, 1)


# Restore blurred image
restored = wiener_filter(
    blurred, psf, K=0.002
)

# --------------------------------
# 4. DISPLAY RESULTS
# --------------------------------

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(blurred, cmap='gray')
plt.title('Motion Blurred Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(restored, cmap='gray')
plt.title('Wiener Restored Image')
plt.axis('off')

plt.tight_layout()
plt.show()
