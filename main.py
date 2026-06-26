import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# =========================
# Image Path
# =========================

img_path = "input/test.jpg"

img = cv2.imread(img_path)

if img is None:
    print("Image not found.")
    exit()

os.makedirs("output", exist_ok=True)

# =========================
# Grayscale
# =========================

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imwrite("output/gray.jpg", gray)

# =========================
# Subsampling
# =========================

sub = gray[::2, ::2]

cv2.imwrite("output/subsampled.jpg", sub)

# =========================
# Compression
# =========================

cv2.imwrite(
    "output/compressed.jpg",
    img,
    [cv2.IMWRITE_JPEG_QUALITY, 30]
)

compressed = cv2.imread("output/compressed.jpg")

# =========================
# Otsu Thresholding
# =========================

_, otsu = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

cv2.imwrite("output/otsu.jpg", otsu)

# =========================
# Canny Edge Detection
# =========================

canny = cv2.Canny(gray, 100, 200)

cv2.imwrite("output/canny.jpg", canny)

# =========================
# Histogram
# =========================

hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

plt.figure(figsize=(8,5))
plt.plot(hist)
plt.title("Histogram")
plt.xlabel("Pixel Value")
plt.ylabel("Frequency")
plt.grid()
plt.savefig("output/histogram.png")

# =========================
# Display Results
# =========================

titles = [
    "Original",
    "Gray",
    "Subsampled",
    "Otsu",
    "Canny"
]

images = [
    cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
    gray,
    sub,
    otsu,
    canny
]

plt.figure(figsize=(15,6))

for i in range(5):
    plt.subplot(1,5,i+1)

    if i == 0:
        plt.imshow(images[i])
    else:
        plt.imshow(images[i], cmap="gray")

    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()

print("Processing Complete.")
print("Results saved in output folder.")