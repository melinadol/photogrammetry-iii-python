"""Lab 2 – Simple operations on grey values.

Tasks (assignment sheet):
  • mean μ and standard deviation σ of the grey values
  • rotate the image by 90°
  • negative image  g' = 255 − g
  • brightness shift g' = g + g0 for several g0
"""
import numpy as np

from photo3 import load_gray, save

img = load_gray("ph3_2a.tif")
print(f"image size: {img.shape[1]} × {img.shape[0]} pixels")

# 1. statistics, computed by hand and checked against numpy
n = img.size
mu = img.sum() / n
sigma = np.sqrt(((img - mu) ** 2).sum() / (n - 1))
print(f"mean μ = {mu:.2f}   std σ = {sigma:.2f}   (numpy: {img.mean():.2f}, {img.std(ddof=1):.2f})")

# 2. rotation by 90° (counter-clockwise): new[r, c] = old[c, W-1-r]
rot = img.T[::-1, :]
assert np.array_equal(rot, np.rot90(img))
save(rot, "lab02_rotated_90.jpg")

# 3. negative
neg = 255 - img
save(neg, "lab02_negative.jpg")
print(f"negative: mean = {neg.mean():.2f} (= 255 − μ), σ unchanged = {neg.std(ddof=1):.2f}")

# 4. brightness shifts – values are clipped to 0..255, which changes σ too
for g0 in (-80, -40, 40, 80):
    b = np.clip(img + g0, 0, 255)
    clipped = np.mean((img + g0 < 0) | (img + g0 > 255)) * 100
    save(b, f"lab02_brightness_{g0:+d}.jpg")
    print(f"g0 = {g0:+4d}: mean = {b.mean():6.2f}, σ = {b.std(ddof=1):5.2f}, clipped pixels = {clipped:4.1f} %")

print("""
Observations
 - A pure shift g0 moves the mean by g0 and leaves σ unchanged, until pixels saturate
   at 0 or 255. After that, information is lost and σ drops.
 - The negative keeps σ and maps μ to 255 − μ. No information is lost.""")
