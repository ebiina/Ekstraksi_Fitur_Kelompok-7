import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import graycomatrix, graycoprops

# Ganti dengan path file yang sesuai
img = cv2.imread(r"example.jpg")

# Konversi warna
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# === Histogram Warna (RGB) ===
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
color = ('r','g','b')
for i, col in enumerate(color):
    hist = cv2.calcHist([img_rgb], [i], None, [256], [0,256])
    plt.plot(hist, color=col)
    plt.xlim([0,256])
plt.title("Histogram Warna (RGB)")

# === Histogram Intensitas (Grayscale) ===
plt.subplot(1,3,2)
hist_gray = cv2.calcHist([img_gray], [0], None, [256], [0,256])
plt.plot(hist_gray, color='black')
plt.title("Histogram Intensitas")
plt.xlabel("Level Intensitas")
plt.ylabel("Frekuensi")
plt.xlim([0,256])

# === Fitur Tekstur (GLCM) ===
glcm = graycomatrix(img_gray, [1], [0], symmetric=True, normed=True)
contrast = graycoprops(glcm, 'contrast')[0,0]
homogeneity = graycoprops(glcm, 'homogeneity')[0,0]
energy = graycoprops(glcm, 'energy')[0,0]

plt.subplot(1,3,3)
features = ['Kontras', 'Homogenitas', 'Energi']
values = [contrast, homogeneity, energy]
plt.bar(features, values, color=['red','green','blue'])
plt.title("Fitur Tekstur (GLCM)")

plt.tight_layout()
plt.show()
