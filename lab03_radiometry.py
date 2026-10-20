"""Lab 3 – Resolution, colour and point operations.

1. thresholding (1-bit image) with several thresholds
2. radiometric resolution 8 → 4 and 2 bit
3. spatial resolution 1:4, file sizes, ground pixel size (GSD) and suitable scale
4. histogram, histogram equalisation, effect of brightness/contrast on statistics
5. colour: splitting an RGB image into channels
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from photo3 import OUT, load_gray, load_rgb, save

img = load_gray("ph3_2a.tif")
H, W = img.shape

# 1. thresholding
for t in (64, 128, 180):
    save(np.where(img >= t, 255, 0), f"lab03_threshold_{t}.png")
print("1. thresholds 64/128/180 saved. A two-tone image keeps only the outlines of high-contrast objects.")

# 2. radiometric resolution: keep the top `bits` bits, show in the 0..255 range
for bits in (4, 2):
    levels = 2 ** bits
    q = np.floor(img / 256 * levels)                 # 0 .. levels-1
    save(q * 255 / (levels - 1), f"lab03_{bits}bit.png")
    print(f"2. {bits}-bit: {levels} grey levels, raw size {H * W * bits / 8 / 1024:.0f} KB "
          f"(8-bit: {H * W / 1024:.0f} KB)")

# 3. spatial resolution 1:4 (a) by averaging 4×4 blocks (b) by keeping every 4th pixel
h4, w4 = H // 4 * 4, W // 4 * 4
avg = img[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4).mean(axis=(1, 3))
save(avg, "lab03_res_1to4_average.png")
save(img[::4, ::4], "lab03_res_1to4_subsample.png")
dpi = 400
pix_mm = 25.4 / dpi
print(f"3. 1:4 → {avg.shape[1]}×{avg.shape[0]} pixels, 16× fewer, file 16× smaller.")
side_in = W / dpi
for d, b in ((1000, 8), (400, 4)):
    size = (side_in * d) ** 2 * b / 8 / 1024 ** 2
    print(f"   scanned at {d} dpi, {b} bit: {size:.1f} MB")
H_m, c_m = 700, 0.150
gsd = pix_mm / 1000 * H_m / c_m
print(f"   pixel {1000 * pix_mm:.1f} µm × (H/c = {H_m / c_m:.0f}) → ground pixel {gsd:.3f} m")
for p_print in (0.1, 0.15):
    print(f"   if the printed pixel must be ≤ {p_print} mm → scale ≈ 1:{gsd / (p_print / 1000):.0f}")

# 4. histogram & equalisation (implemented with the cumulative histogram)
def stats(a):
    return f"μ = {a.mean():6.2f}, σ = {a.std(ddof=1):5.2f}"

hist = np.bincount(img.astype(int).ravel(), minlength=256)
cdf = hist.cumsum() / hist.sum()
eq = np.floor(255 * cdf[img.astype(int)])
brighter = np.clip(img + 40, 0, 255)
contrast = np.clip((img - img.mean()) * 1.5 + img.mean(), 0, 255)
save(eq, "lab03_equalised.png")
print("4. original  ", stats(img))
print("   equalised ", stats(eq), "  (flat histogram → σ ≈ 255/√12 ≈ 73.6)")
print("   +40 bright", stats(brighter), "  (μ shifts, σ unchanged unless clipped)")
print("   contrast×1.5", stats(contrast), "(σ scales by 1.5, μ unchanged unless clipped)")
fig, axs = plt.subplots(1, 4, figsize=(14, 3))
for ax, a, t in zip(axs, (img, eq, brighter, contrast),
                    ("original", "equalised", "brightness +40", "contrast ×1.5")):
    ax.hist(a.ravel(), bins=256, range=(0, 255), color="0.3")
    ax.set_title(t, fontsize=9); ax.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "lab03_histograms.png", dpi=120)

# 5. colour channels
rgb = load_rgb("ph3_3a.tif")
for i, ch in enumerate("RGB"):
    save(rgb[..., i], f"lab03_channel_{ch}.png")
    print(f"5. channel {ch}: {stats(rgb[..., i])}")
print("   Each channel is a grey image of how much red/green/blue each surface reflects;\n"
      "   compare them side by side to see which objects separate best in which channel.")
