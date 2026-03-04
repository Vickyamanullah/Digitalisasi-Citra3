import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# ===============================
# LOAD IMAGE
# ===============================
img_miring = cv2.imread("miring.jpeg")
img_lurus = cv2.imread("lurus.jpeg")

height, width = img_miring.shape[:2]

# ===============================
# FUNGSI EVALUASI
# ===============================
def mse(img1, img2):
    return np.mean((img1 - img2) ** 2)

def psnr(img1, img2):
    mse_val = mse(img1, img2)
    if mse_val == 0:
        return 100
    return 20 * np.log10(255.0 / np.sqrt(mse_val))

def ukur_waktu_affine(matrix):
    total = 0
    for _ in range(30):
        start = time.perf_counter()
        cv2.warpAffine(img_miring, matrix, (width, height))
        end = time.perf_counter()
        total += (end - start)
    return total / 30

def ukur_waktu_perspective(matrix, flag):
    total = 0
    for _ in range(30):
        start = time.perf_counter()
        cv2.warpPerspective(img_miring, matrix, (width, height), flags=flag)
        end = time.perf_counter()
        total += (end - start)
    return total / 30

def ukur_waktu_affine_lurus(matrix):
    total = 0
    for _ in range(30):
        start = time.perf_counter()
        cv2.warpAffine(img_lurus, matrix, (width, height))
        end = time.perf_counter()
        total += (end - start)
    return total / 30

def ukur_waktu_perspective_lurus(matrix, flag):
    total = 0
    for _ in range(30):
        start = time.perf_counter()
        cv2.warpPerspective(img_lurus, matrix, (width, height), flags=flag)
        end = time.perf_counter()
        total += (end - start)
    return total / 30

# ===============================
# TRANSFORMASI DASAR (MIRING)
# ===============================

# Translasi
T = np.array([[1, 0, 50],
              [0, 1, 30]], dtype=np.float32)
translasi = cv2.warpAffine(img_miring, T, (width, height))

# Rotasi
R = cv2.getRotationMatrix2D((width/2, height/2), 10, 1)
rotasi = cv2.warpAffine(img_miring, R, (width, height))

# Scaling
S = np.array([[1.2, 0, 0],
              [0, 1.2, 0]], dtype=np.float32)
scaling = cv2.warpAffine(img_miring, S, (width, height))

# Affine
pts1 = np.float32([[50,50], [200,50], [50,200]])
pts2 = np.float32([[10,100], [200,50], [100,250]])
M_affine = cv2.getAffineTransform(pts1, pts2)
affine = cv2.warpAffine(img_miring, M_affine, (width, height))

# ===============================
# REGISTRASI PERSPEKTIF (MIRING -> LURUS)
# ===============================

pts_miring = np.float32([
    [120, 80],
    [520, 100],
    [100, 600],
    [540, 620]
])

pts_lurus = np.float32([
    [0, 0],
    [width-1, 0],
    [0, height-1],
    [width-1, height-1]
])

M_reg = cv2.getPerspectiveTransform(pts_miring, pts_lurus)

nearest = cv2.warpPerspective(img_miring, M_reg, (width, height), flags=cv2.INTER_NEAREST)
bilinear = cv2.warpPerspective(img_miring, M_reg, (width, height), flags=cv2.INTER_LINEAR)
bicubic = cv2.warpPerspective(img_miring, M_reg, (width, height), flags=cv2.INTER_CUBIC)

# ===============================
# TRANSFORMASI DASAR (LURUS)
# ===============================

# Translasi
translasi_lurus = cv2.warpAffine(img_lurus, T, (width, height))

# Rotasi
rotasi_lurus = cv2.warpAffine(img_lurus, R, (width, height))

# Scaling
scaling_lurus = cv2.warpAffine(img_lurus, S, (width, height))

# Affine
affine_lurus = cv2.warpAffine(img_lurus, M_affine, (width, height))

# Perspektif (gunakan matriks registrasi yang sama)
perspektif_lurus = cv2.warpPerspective(img_lurus, M_reg, (width, height), flags=cv2.INTER_CUBIC)

# ===============================
# EVALUASI MIRING
# ===============================

print("\n=== EVALUASI TRANSFORMASI (MIRING) ===\n")

img_miring_resize = cv2.resize(img_miring, (width, height))

print("TRANSLASI")
print("MSE  :", mse(img_miring_resize, translasi))
print("PSNR :", psnr(img_miring_resize, translasi))
print(f"Time : {ukur_waktu_affine(T):.8f} detik\n")

print("ROTASI")
print("MSE  :", mse(img_miring_resize, rotasi))
print("PSNR :", psnr(img_miring_resize, rotasi))
print(f"Time : {ukur_waktu_affine(R):.8f} detik\n")

print("SCALING")
print("MSE  :", mse(img_miring_resize, scaling))
print("PSNR :", psnr(img_miring_resize, scaling))
print(f"Time : {ukur_waktu_affine(S):.8f} detik\n")

print("AFFINE")
print("MSE  :", mse(img_miring_resize, affine))
print("PSNR :", psnr(img_miring_resize, affine))
print(f"Time : {ukur_waktu_affine(M_affine):.8f} detik\n")

print("PERSPEKTIF - NEAREST")
print("MSE  :", mse(img_miring_resize, nearest))
print("PSNR :", psnr(img_miring_resize, nearest))
print(f"Time : {ukur_waktu_perspective(M_reg, cv2.INTER_NEAREST):.8f} detik\n")

print("PERSPEKTIF - BILINEAR")
print("MSE  :", mse(img_miring_resize, bilinear))
print("PSNR :", psnr(img_miring_resize, bilinear))
print(f"Time : {ukur_waktu_perspective(M_reg, cv2.INTER_LINEAR):.8f} detik\n")

print("PERSPEKTIF - BICUBIC")
print("MSE  :", mse(img_miring_resize, bicubic))
print("PSNR :", psnr(img_miring_resize, bicubic))
print(f"Time : {ukur_waktu_perspective(M_reg, cv2.INTER_CUBIC):.8f} detik\n")

# ===============================
# EVALUASI TRANSFORMASI (LURUS)
# ===============================

print("\n=== EVALUASI TRANSFORMASI (LURUS) ===\n")

img_lurus_resize = cv2.resize(img_lurus, (width, height))

print("TRANSLASI")
print("MSE  :", mse(img_lurus_resize, translasi_lurus))
print("PSNR :", psnr(img_lurus_resize, translasi_lurus))
print(f"Time : {ukur_waktu_affine_lurus(T):.8f} detik\n")

print("ROTASI")
print("MSE  :", mse(img_lurus_resize, rotasi_lurus))
print("PSNR :", psnr(img_lurus_resize, rotasi_lurus))
print(f"Time : {ukur_waktu_affine_lurus(R):.8f} detik\n")

print("SCALING")
print("MSE  :", mse(img_lurus_resize, scaling_lurus))
print("PSNR :", psnr(img_lurus_resize, scaling_lurus))
print(f"Time : {ukur_waktu_affine_lurus(S):.8f} detik\n")

print("AFFINE")
print("MSE  :", mse(img_lurus_resize, affine_lurus))
print("PSNR :", psnr(img_lurus_resize, affine_lurus))
print(f"Time : {ukur_waktu_affine_lurus(M_affine):.8f} detik\n")

print("PERSPEKTIF - NEAREST")
persp_nearest_lurus = cv2.warpPerspective(img_lurus, M_reg, (width, height), flags=cv2.INTER_NEAREST)
print("MSE  :", mse(img_lurus_resize, persp_nearest_lurus))
print("PSNR :", psnr(img_lurus_resize, persp_nearest_lurus))
print(f"Time : {ukur_waktu_perspective_lurus(M_reg, cv2.INTER_NEAREST):.8f} detik\n")

print("PERSPEKTIF - BILINEAR")
persp_bilinear_lurus = cv2.warpPerspective(img_lurus, M_reg, (width, height), flags=cv2.INTER_LINEAR)
print("MSE  :", mse(img_lurus_resize, persp_bilinear_lurus))
print("PSNR :", psnr(img_lurus_resize, persp_bilinear_lurus))
print(f"Time : {ukur_waktu_perspective_lurus(M_reg, cv2.INTER_LINEAR):.8f} detik\n")

print("PERSPEKTIF - BICUBIC")
persp_bicubic_lurus = cv2.warpPerspective(img_lurus, M_reg, (width, height), flags=cv2.INTER_CUBIC)
print("MSE  :", mse(img_lurus_resize, persp_bicubic_lurus))
print("PSNR :", psnr(img_lurus_resize, persp_bicubic_lurus))
print(f"Time : {ukur_waktu_perspective_lurus(M_reg, cv2.INTER_CUBIC):.8f} detik\n")

# ===============================
# EVALUASI REGISTRASI
# ===============================

print("\n=== EVALUASI REGISTRASI (MIRING -> LURUS) ===\n")

img_lurus_resize = cv2.resize(img_lurus, (width, height))

print("REGISTRASI (BICUBIC)")
print("MSE :", mse(img_lurus_resize, bicubic))
print("PSNR :", psnr(img_lurus_resize, bicubic))

print("\n=== ANALISIS INTERPOLASI ===\n")

psnr_nearest = psnr(img_lurus_resize, nearest)
psnr_bilinear = psnr(img_lurus_resize, bilinear)
psnr_bicubic = psnr(img_lurus_resize, bicubic)

print("PSNR Nearest :", psnr_nearest)
print("PSNR Bilinear :", psnr_bilinear)
print("PSNR Bicubic :", psnr_bicubic)

psnr_values = {
    "Nearest": psnr_nearest,
    "Bilinear": psnr_bilinear,
    "Bicubic": psnr_bicubic
}

best_method = max(psnr_values, key=psnr_values.get)

print("\nMetode interpolasi terbaik (berdasarkan PSNR):", best_method)

# ===============================
# VISUALISASI
# ===============================

plt.figure(figsize=(15,10))
plt.subplot(2,3,1);plt.title("Asli (Miring)");plt.imshow(cv2.cvtColor(img_miring, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,2);plt.title("Translasi");plt.imshow(cv2.cvtColor(translasi, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,3);plt.title("Rotasi");plt.imshow(cv2.cvtColor(rotasi, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,4);plt.title("Scaling");plt.imshow(cv2.cvtColor(scaling, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,5);plt.title("Affine");plt.imshow(cv2.cvtColor(affine, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,6);plt.title("Registrasi (Bicubic)");plt.imshow(cv2.cvtColor(bicubic, cv2.COLOR_BGR2RGB));plt.axis("off")

plt.tight_layout()
plt.show()

# ===============================
# VISUALISASI TRANSFORMASI LURUS
# ===============================

plt.figure(figsize=(15,10))
plt.subplot(2,3,1);plt.title("Asli (Lurus)");plt.imshow(cv2.cvtColor(img_lurus, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,2);plt.title("Translasi (Lurus)");plt.imshow(cv2.cvtColor(translasi_lurus, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,3);plt.title("Rotasi (Lurus)");plt.imshow(cv2.cvtColor(rotasi_lurus, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,4);plt.title("Scaling (Lurus)");plt.imshow(cv2.cvtColor(scaling_lurus, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,5);plt.title("Affine (Lurus)");plt.imshow(cv2.cvtColor(affine_lurus, cv2.COLOR_BGR2RGB));plt.axis("off")
plt.subplot(2,3,6);plt.title("Perspektif Bicubic (Lurus)");plt.imshow(cv2.cvtColor(perspektif_lurus, cv2.COLOR_BGR2RGB));plt.axis("off")

plt.tight_layout()
plt.show()
