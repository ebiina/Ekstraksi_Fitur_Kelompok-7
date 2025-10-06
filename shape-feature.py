import cv2
import matplotlib.pyplot as plt

# === Load gambar ===
img_path = r"example.jpg"
img = cv2.imread(img_path)

if img is None:
    raise FileNotFoundError("❌ Gambar tidak ditemukan. Cek path: " + img_path)

# Ubah ke grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Threshold biner
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Cari kontur
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# === 1. Boundary ===
img_boundary = img.copy()
cv2.drawContours(img_boundary, contours, -1, (0,255,0), 2)

# === 2. Kontur ===
img_contour = img.copy()
cv2.drawContours(img_contour, contours, -1, (255,0,0), 2)

# === 3. Momen (Area, Perimeter, Centroid) ===
img_moments = img.copy()
for i, cnt in enumerate(contours):
    M = cv2.moments(cnt)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = 0, 0

    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    # Gambar kontur
    cv2.drawContours(img_moments, [cnt], -1, (0, 255, 0), 2)
    # Gambar centroid
    cv2.circle(img_moments, (cx, cy), 5, (0, 0, 255), -1)
    # Tambahkan teks ke gambar
    text = f"A={area:.1f}, P={perimeter:.1f}"
    cv2.putText(img_moments, text, (cx+10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,0,0), 1)

# === Plot hasil ===
plt.figure(figsize=(15,5))

plt.subplot(1,4,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Asli")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(cv2.cvtColor(img_boundary, cv2.COLOR_BGR2RGB))
plt.title("Boundary")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(cv2.cvtColor(img_contour, cv2.COLOR_BGR2RGB))
plt.title("Kontur")
plt.axis("off")

plt.subplot(1,4,4)
plt.imshow(cv2.cvtColor(img_moments, cv2.COLOR_BGR2RGB))
plt.title("Momen (Area & Perimeter)")
plt.axis("off")

plt.tight_layout()
plt.show()
 