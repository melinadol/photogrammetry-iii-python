"""Exercise 6 – Orthophoto: grey value of one orthophoto pixel (and of a whole tile).

Aerial photo ~1:6000 (RMK TOP 23/15, c = 152.611 mm), scanned at 1200 dpi.
Orthophoto 1:2000 with 100 µm pixels → ground pixel 0.20 m.

Steps for an orthophoto pixel (X, Y):
  1. Z from the DEM: inverse-distance-squared weighting of the 4 surrounding nodes
  2. (X, Y, Z) → image (x, y) in mm with the full collinearity equations
  3. (x, y) mm → (i, j) pixels with an affine transformation fitted to the
     4 fiducial marks (least squares, 2 redundant observations)
  4. grey value by bilinear interpolation (and nearest neighbour, for comparison)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from photo3 import OUT, load_gray, rotation_matrix, save

# ------------------------------------------------------------------ data (sheet)
c, xo, yo = 152.611, -0.008, 0.000                       # mm
fid_xy = np.array([[-113.006, -0.001], [112.999, -0.001],
                   [-0.007, -112.997], [-0.007, 113.003]])  # calibrated (mm)
fid_ij = np.array([[173, 5475], [10768, 5523], [5448, 10797], [5494, 201]])  # pixels
omega, phi, kappa = np.radians([-1.39408, 1.21213, -44.83810])
O = np.array([480865.778, 4202482.850, 1018.965])
dem_x = np.array([480550, 480580, 480610, 480640, 480670.])
dem_y = np.array([4202350, 4202320, 4202290, 4202260, 4202230.])
dem_z = np.array([[195.18, 194.02, 194.50, 193.61, 193.22],
                  [196.20, 197.01, 196.40, 194.98, 194.15],
                  [196.76, 197.32, 197.02, 195.63, 195.11],
                  [198.20, 197.77, 197.18, 196.33, 195.84],
                  [199.66, 200.43, 199.51, 198.12, 196.99]])
tile_i0, tile_j0 = 4804, 7722          # first column / row of Ph3_6.tif in the full scan
tile = load_gray("Ph3_6.tif")
R = rotation_matrix(omega, phi, kappa)

# ------------------------------------------------------------------ resolution check
scan_um = 25.4e3 / 1200
scale = 6000
ground_scan = scan_um * 1e-6 * scale
ground_ortho = 100e-6 * 2000
print(f"scan pixel {scan_um:.1f} µm → {ground_scan:.3f} m on the ground; "
      f"orthophoto pixel {ground_ortho:.2f} m → resolution is "
      f"{'sufficient' if ground_scan < ground_ortho else 'NOT sufficient'} "
      f"({ground_ortho / ground_scan:.1f}× finer)")

# ------------------------------------------------------------------ 3. affine (mm → px)
A = np.zeros((8, 6)); L = np.zeros(8)
for k, ((x, y), (i, j)) in enumerate(zip(fid_xy, fid_ij)):
    A[2 * k] = [x, y, 1, 0, 0, 0]; L[2 * k] = i
    A[2 * k + 1] = [0, 0, 0, x, y, 1]; L[2 * k + 1] = j
a, *_ = np.linalg.lstsq(A, L, rcond=None)
v = A @ a - L
s0 = np.sqrt(v @ v / (8 - 6))
print(f"\naffine mm→px: i = {a[0]:.4f}x + {a[1]:.4f}y + {a[2]:.2f},  "
      f"j = {a[3]:.4f}x + {a[4]:.4f}y + {a[5]:.2f}")
print(f"  residuals (px): {np.round(v, 2)}   σ0 = {s0:.2f} px")
print(f"  pixel size from the affine: {1000 / np.hypot(a[0], a[3]):.2f} × {1000 / np.hypot(a[1], a[4]):.2f} µm")


def dem_height(X, Y):
    """IDW (1/d²) with the four surrounding DEM nodes."""
    X, Y = np.atleast_1d(X), np.atleast_1d(Y)
    ci = np.clip(np.searchsorted(dem_x, X) - 1, 0, len(dem_x) - 2)
    ri = np.clip(np.searchsorted(-dem_y, -Y) - 1, 0, len(dem_y) - 2)
    num = np.zeros_like(X, dtype=float); den = np.zeros_like(X, dtype=float)
    exact = np.full(X.shape, np.nan)
    for dr in (0, 1):
        for dc in (0, 1):
            nx, ny = dem_x[ci + dc], dem_y[ri + dr]
            nz = dem_z[ri + dr, ci + dc]
            d2 = (X - nx) ** 2 + (Y - ny) ** 2
            exact = np.where(d2 == 0, nz, exact)
            w = 1 / np.where(d2 == 0, 1, d2)
            num += w * nz; den += w
    return np.where(np.isnan(exact), num / den, exact)


def ground_to_image_mm(X, Y, Z):
    d = np.stack([X - O[0], Y - O[1], Z - O[2]], axis=-1) @ R.T
    return xo - c * d[..., 0] / d[..., 2], yo - c * d[..., 1] / d[..., 2]


def mm_to_tile(x, y):
    i = a[0] * x + a[1] * y + a[2]
    j = a[3] * x + a[4] * y + a[5]
    return i - tile_i0, j - tile_j0          # column, row inside Ph3_6.tif


def bilinear(img, col, row):
    i0, j0 = np.floor(col).astype(int), np.floor(row).astype(int)
    b, a_ = col - i0, row - j0               # b along i (columns), a along j (rows)
    g = lambda jj, ii: img[jj, ii]           # noqa: E731
    return ((1 - a_) * (1 - b) * g(j0, i0) + (1 - a_) * b * g(j0, i0 + 1)
            + a_ * (1 - b) * g(j0 + 1, i0) + a_ * b * g(j0 + 1, i0 + 1))


def nearest(img, col, row):
    return img[np.rint(row).astype(int), np.rint(col).astype(int)]


# ------------------------------------------------------------------ one pixel
X, Y = 480605.1, 4202295.1           # centre of the 0.2 m pixel [480605.0, 480605.2) × …
Z = dem_height(X, Y)[0]
x, y = ground_to_image_mm(X, Y, Z)
col, row = mm_to_tile(x, y)
print(f"\northophoto pixel  X = {X:.2f}, Y = {Y:.2f}")
print(f"  DEM height (IDW 1/d²)       Z = {Z:.3f} m")
print(f"  image coordinates           x = {x:.3f} mm, y = {y:.3f} mm")
print(f"  pixel in the full scan      i = {col + tile_i0:.2f}, j = {row + tile_j0:.2f}")
print(f"  pixel in Ph3_6.tif          col = {col:.2f}, row = {row:.2f}")
print(f"  grey value  bilinear = {bilinear(tile, col, row):.2f}   "
      f"nearest neighbour = {nearest(tile, col, row):.0f}")
print("  4 neighbours:", tile[int(row):int(row) + 2, int(col):int(col) + 2].tolist())

# ------------------------------------------------------------------ optional: whole tile
gx = np.arange(480540, 480680, 0.2) + 0.1
gy = np.arange(4202360, 4202220, -0.2) - 0.1
GX, GY = np.meshgrid(gx, gy)
GZ = dem_height(GX.ravel(), GY.ravel()).reshape(GX.shape)
cc, rr = mm_to_tile(*ground_to_image_mm(GX, GY, GZ))
inside = (cc >= 0) & (rr >= 0) & (cc < tile.shape[1] - 1) & (rr < tile.shape[0] - 1)
ortho = np.full(GX.shape, np.nan)
ortho[inside] = bilinear(tile, cc[inside], rr[inside])
rows = np.where(inside.any(axis=1))[0]; cols = np.where(inside.any(axis=0))[0]
crop = ortho[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
save(np.nan_to_num(crop, nan=255), "ex06_orthophoto_tile.png")

fig, axs = plt.subplots(1, 2, figsize=(11, 5))
axs[0].imshow(tile, cmap="gray"); axs[0].plot(col, row, "r+", ms=14)
axs[0].set_title("Ph3_6.tif (part of the aerial image)", fontsize=10)
ext = [gx[cols[0]], gx[cols[-1]], gy[rows[-1]], gy[rows[0]]]
axs[1].imshow(crop, cmap="gray", extent=ext); axs[1].plot(X, Y, "r+", ms=14)
axs[1].set_title("orthophoto of the tile, 0.20 m pixels", fontsize=10)
axs[1].ticklabel_format(useOffset=False, style="plain"); axs[1].tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(OUT / "ex06_orthophoto.png", dpi=130)
print(f"\nwhole-tile orthophoto: {crop.shape[1]} × {crop.shape[0]} pixels → outputs/ex06_orthophoto.png")
