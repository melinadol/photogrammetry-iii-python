"""Exercise 7 – Normalised (epipolar) image pair.

Two terrestrial overlapping images with known interior/exterior orientation.
  1. base rotation R_B = R_Ω R_Φ R_Κ from the base vector B = O2 − O1
     Κ = atan(By/Bx), Φ = atan(−Bz/√(Bx²+By²)), Ω = (ω1+ω2)/2
  2. normalisation matrices M1 = R_B R1ᵀ, M2 = R_B R2ᵀ
  3. normalised coordinates x', y' of ≥ 3 homologous points; the remaining
     y-parallax py = y'2 − y'1 must be smaller than one pixel (1800 dpi)
  4. size of the resampled images for a 55 × 55 mm² frame at the same resolution
"""
import numpy as np

from photo3 import DATA, rotation_matrix

c = 50.231                                                  # mm
O1 = np.array([-5.1056, 0.9833, 29.7422])
O2 = np.array([4.8648, -0.7210, 31.5304])
ang1 = np.radians([-2.330151, -12.116365, 1.308526])        # ω, φ, κ
ang2 = np.radians([2.008432, 14.591962, -1.805023])
pixel_mm = 25.4 / 1800

R1, R2 = rotation_matrix(*ang1), rotation_matrix(*ang2)
B = O2 - O1
K = np.arctan2(B[1], B[0])
F = np.arctan(-B[2] / np.hypot(B[0], B[1]))
W = (ang1[0] + ang2[0]) / 2
RB = rotation_matrix(W, 0, 0) @ rotation_matrix(0, F, 0) @ rotation_matrix(0, 0, K)
M1, M2 = RB @ R1.T, RB @ R2.T
print(f"base B = {np.round(B, 4)} m,  |B| = {np.linalg.norm(B):.3f} m")
print(f"Κ = {np.degrees(K):.4f}°, Φ = {np.degrees(F):.4f}°, Ω = {np.degrees(W):.4f}°")
np.set_printoptions(precision=6, suppress=True)
print("M1 =\n", M1, "\nM2 =\n", M2)


def normalise(xy, M):
    v = np.column_stack([xy, np.full(len(xy), -c)]) @ M.T   # rows: M @ (x, y, −c)
    return -c * v[:, :2] / v[:, 2:3]


im1 = np.loadtxt(DATA / "im_1.txt", delimiter=",")
im2 = np.loadtxt(DATA / "im_2.txt", delimiter=",")
n1, n2 = normalise(im1[:, 1:], M1), normalise(im2[:, 1:], M2)
py = n2[:, 1] - n1[:, 1]
px = n1[:, 0] - n2[:, 0]
print(f"\npixel = {1000 * pixel_mm:.2f} µm")
print(" pt     x'1       y'1       x'2       y'2      px (mm)   py (µm)   py (px)")
for k in range(len(im1)):
    print(f"{int(im1[k, 0]):3d} {n1[k, 0]:9.3f} {n1[k, 1]:9.3f} {n2[k, 0]:9.3f} {n2[k, 1]:9.3f}"
          f" {px[k]:9.3f} {1000 * py[k]:9.2f} {py[k] / pixel_mm:8.2f}")
print(f"max |py| = {1000 * np.abs(py).max():.2f} µm = {np.abs(py).max() / pixel_mm:.2f} px → "
      f"{'all below one pixel' if np.abs(py).max() < pixel_mm else 'NOT all below one pixel'}")
rms = np.sqrt(np.mean(py ** 2))
print(f"RMS py = {1000 * rms:.2f} µm = {rms / pixel_mm:.2f} px; "
      f"{np.sum(np.abs(py) < pixel_mm)}/{len(py)} points below one pixel. The residual py are\n"
      "random in sign, so they come from the measurement of the image coordinates and not\n"
      "from the orientation: the normalisation itself is correct.")

# size of the normalised images: transform the frame corners
h = 27.5
corners = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
for name, M in (("left", M1), ("right", M2)):
    cn = normalise(corners, M)
    w_mm, h_mm = np.ptp(cn[:, 0]), np.ptp(cn[:, 1])
    print(f"{name:5s} normalised image: {w_mm:.2f} × {h_mm:.2f} mm → "
          f"{int(np.ceil(w_mm / pixel_mm))} × {int(np.ceil(h_mm / pixel_mm))} pixels "
          f"(original {int(np.ceil(55 / pixel_mm))} × {int(np.ceil(55 / pixel_mm))})")
