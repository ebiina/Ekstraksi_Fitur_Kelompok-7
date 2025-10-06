import cv2
import matplotlib.pyplot as plt

# === Load gambar ===
img_path = r"example.jpg"
img = cv2.imread(img_path)

if img is None:
    raise FileNotFoundError("❌ Gambar tidak ditemukan. Cek path: " + img_path)

# Ubah ke grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# === SIFT ===
sift = cv2.SIFT_create()
kp_sift, des_sift = sift.detectAndCompute(gray, None)
img_sift = cv2.drawKeypoints(img, kp_sift, None,
                             flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                             color=(0,255,0))
print(f"[SIFT] Jumlah keypoints: {len(kp_sift)}, Descriptor shape: {des_sift.shape}")

# === ORB ===
orb = cv2.ORB_create()
kp_orb, des_orb = orb.detectAndCompute(gray, None)
img_orb = cv2.drawKeypoints(img, kp_orb, None, color=(255,0,0))
print(f"[ORB] Jumlah keypoints: {len(kp_orb)}, Descriptor shape: {des_orb.shape}")

# === Tampilkan hasil ===
plt.figure(figsize=(14,6))

plt.subplot(1,3,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Gambar Asli")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(cv2.cvtColor(img_sift, cv2.COLOR_BGR2RGB))
plt.title("Keypoints SIFT")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(cv2.cvtColor(img_orb, cv2.COLOR_BGR2RGB))
plt.title("Keypoints ORB")
plt.axis("off")

plt.tight_layout()
plt.show()