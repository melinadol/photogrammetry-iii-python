"""Lab 4 – Derivative (edge) filters and smoothing filters.

1. Sobel along rows/columns and in the opposite direction; sum the x and y
   results; sharpened = original − filtered.  Own convolution checked
   against scipy. Also Prewitt, Roberts and the two Laplace kernels.
2. Mean and median 3×3 (and 5×5) on images with diffuse and impulse noise.
3. Binomial 5×5 smoothing; original − smoothed = high-pass (detail) image.
"""
import numpy as np
from scipy import ndimage

from photo3 import convolve, load_gray, save

# ---------------------------------------------------------------- 1. edges
SOBEL_C = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])      # ∇C on the sheet
SOBEL_R = SOBEL_C.T                                           # ∇R
KERNELS = {
    "sobel": (SOBEL_C, SOBEL_R),
    "prewitt": (np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]),
                np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])),
    "roberts": (np.array([[1, 1], [-1, -1]]), np.array([[1, -1], [1, -1]])),
}
LAPLACE4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
LAPLACE8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]])

for name in ("ph3_4a.tif", "ph3_4b.tif"):
    P = load_gray(name)
    tag = name[4:6]
    gc = convolve(P, SOBEL_C)
    gc_opp = convolve(P, -SOBEL_C)           # opposite direction
    gr = convolve(P, SOBEL_R)
    gr_opp = convolve(P, -SOBEL_R)
    # In float arithmetic the two opposite directions cancel exactly:
    print(f"{name}: float  ∇C + ∇C(opposite) max = {np.abs(gc + gc_opp).max():.1e}")
    # In 8-bit images (Matlab uint8, Photoshop) negative responses are clipped to 0,
    # so each direction keeps only its own side of every edge. Summing them then
    # gives both sides: clip(g) + clip(−g) = |g|.
    u8 = lambda a: np.clip(a, 0, 255)  # noqa: E731
    sum_c = u8(gc) + u8(gc_opp)
    sum_r = u8(gr) + u8(gr_opp)
    final = u8(sum_c + sum_r)
    enhanced = u8(P - final)              # "enhanced = original − filtered" (sheet)
    print(f"{name}: 8-bit  clip(∇C)+clip(−∇C) = |∇C|: "
          f"{np.allclose(sum_c, np.minimum(np.abs(gc), 255))}")
    edges = final
    save(enhanced, f"lab04_{tag}_enhanced_sheet.png")
    sharp = P - convolve(P, LAPLACE4)        # G = P * (I − w) with w = Laplace
    save(128 + gc / 4, f"lab04_{tag}_sobel_C.png")
    save(128 + gr / 4, f"lab04_{tag}_sobel_R.png")
    save(edges / edges.max() * 255, f"lab04_{tag}_sobel_magnitude.png")
    save(sharp, f"lab04_{tag}_sharpened_laplace.png")
    for k, (wc, wr) in KERNELS.items():
        mag = np.abs(convolve(P, wc)) + np.abs(convolve(P, wr))
        save(mag / mag.max() * 255, f"lab04_{tag}_{k}_magnitude.png")
    for k, w in (("laplace4", LAPLACE4), ("laplace8", LAPLACE8)):
        save(128 + convolve(P, w), f"lab04_{tag}_{k}.png")

# own convolution == library convolution?
P = load_gray("ph3_4a.tif")
diff = np.abs(convolve(P, SOBEL_C) - ndimage.convolve(P, SOBEL_C, mode="constant"))
print(f"own convolution vs scipy.ndimage.convolve: max difference = {diff.max():.1e}")

# ---------------------------------------------------------------- 2. smoothing
clean = load_gray("ph3_4c.tif")
rmse = lambda a: np.sqrt(np.mean((a - clean) ** 2))  # noqa: E731
print("\nRMSE against the noise-free image (lower = better):")
print(f"{'':28s}{'noisy':>8s}{'mean3':>8s}{'median3':>9s}{'mean5':>8s}{'median5':>9s}")
for name, label in (("ph3_4c_1.tif", "diffuse (Gaussian-like) noise"),
                    ("ph3_4c_2.tif", "impulse (salt & pepper)")):
    img = load_gray(name)
    res = [img]
    for s in (3, 5):
        res.append(convolve(img, np.ones((s, s)) / s ** 2))
        res.append(ndimage.median_filter(img, size=s, mode="reflect"))
    # reorder: noisy, mean3, median3, mean5, median5
    tag = name[5:-4]
    for r, n in zip(res[1:], ("mean3", "median3", "mean5", "median5")):
        save(r, f"lab04_{tag}_{n}.png")
    print(f"{label:28s}" + "".join(f"{rmse(r):8.2f} " for r in res))

# ---------------------------------------------------------------- 3. binomial
b = np.array([1, 4, 6, 4, 1])
BINOM = np.outer(b, b) / 256
img = load_gray("ph3_4c_1.tif")
smooth = convolve(img, BINOM)
detail = img - smooth
save(smooth, "lab04_binomial5.png")
save(128 + 2 * detail, "lab04_binomial5_highpass.png")
print(f"\nbinomial 5×5: RMSE {rmse(smooth):.2f}; original − smoothed is a high-pass image "
      f"(mean {detail.mean():.2f}): it holds the noise and the fine detail/edges.")
