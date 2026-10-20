# Digital Photogrammetry & Computer Vision: coursework

Two sets of exercises:

1. **[Photogrammetry III, NTUA (2017)](#photogrammetry-iii-ntua-2017)**: classical digital photogrammetry, rewritten in Python (below).
2. **[MSc Computer Vision & Photogrammetry, UniWA (2022–2024)](msc-computer-vision-uniwa/)**: vanishing points, DLT camera calibration, homography rectification, fundamental matrix with SIFT + RANSAC, dense stereo matching (MATLAB & Python/OpenCV).

## Photogrammetry III, NTUA (2017)

Python solutions to the laboratory exercises of **Photogrammetry III** (7th semester, 2017, School of Rural, Surveying & Geoinformatics Engineering, **National Technical University of Athens**, Laboratory of Photogrammetry).
The course was taught in MATLAB. Here every exercise is rewritten from scratch in Python with NumPy, with the core algorithms (convolution, histogram equalisation, collinearity, affine and projective least squares, bilinear resampling, epipolar normalisation, correlation matching) written out rather than taken from a library.

| # | Topic | Script | What it does |
|---|---|---|---|
| 2 | Grey values | `lab02_image_basics.py` | μ, σ, 90° rotation, negative, brightness shift and saturation |
| 3 | Resolution & radiometry | `lab03_radiometry.py` | thresholding, 8→4/2 bit, 1:4 resampling, file sizes, GSD & scale, histogram equalisation, RGB channels |
| 4 | Filters | `lab04_filters.py` | own convolution (checked against SciPy), Sobel / Prewitt / Roberts / Laplace, sharpening, mean / median / binomial smoothing |
| 5 | Digital rectification | `ex05_rectification.py` | 2D projective transformation by least squares (σ0, residuals, check points), resampling to 5 mm pixels, interactive GCP measuring |
| 6 | Orthophoto | `ex06_orthophoto.py` | fiducial affine, DEM interpolation, collinearity, bilinear vs nearest-neighbour, full orthophoto of the tile |
| 7 | Epipolar images | `ex07_epipolar.py` | base rotation, normalisation matrices, residual y-parallax, size of the resampled images |
| 8 | Image matching | `ex08_image_matching.py` | correlation coefficient, search windows, sub-pixel maximum by paraboloid fit |

```bash
pip install -r requirements.txt
# put the course files in data/ (see data/README.md), then e.g.
python ex06_orthophoto.py
```

## Selected results

### Ex. 6: Orthophoto (aerial image ~1:6000, RMK TOP 23/15, 1200 dpi → orthophoto 1:2000, 0.20 m pixels)

- Resolution check: scan pixel 21.2 µm → 0.127 m on the ground, which is finer than the 0.20 m orthophoto pixel, so the scan is sufficient.
- Fiducial affine transformation: σ0 = 0.49 px (2 redundant observations), pixel 21.33 µm.
- Pixel X = 480605.10, Y = 4202295.10: Z = 196.998 m (IDW 1/d²) → x = −9.948 mm, y = −53.283 mm → full-scan pixel (4993.78, 7995.10) → **g′ = 44.66 bilinear**, 43 nearest neighbour.

![orthophoto](docs/ex06_orthophoto.png)

### Ex. 7: Normalised (epipolar) pair

Residual y-parallax over 18 homologous points: **RMS 9.3 µm = 0.66 px** (pixel 14.1 µm at 1800 dpi). 14 of 18 points fall below one pixel. The largest is 1.19 px, random in sign, so it comes from the image measurements. The normalised images grow from 3898² px to 4596 × 4590 (left) and 5812 × 5639 px (right).

### Ex. 8: Correlation matching

A self-test (matching an image with itself) gives ρ = 1.000 at the same pixel. A global integer shift is used as the initial estimate, then a 9×9 or 11×11 window searches a 21×21 area, and the sub-pixel position comes from a paraboloid fitted to the 5×5 ρ values around the maximum. Well-textured points reach ρ = 0.94–0.97 with consistent results for both window sizes. A low-texture point (31, 44) reaches only ρ ≈ 0.67, and the two window sizes disagree, which is the typical failure case of area-based matching.

![correlation](docs/ex08_8_1_correlation.png)

### Lab 4: Smoothing (RMSE against the noise-free image)

| noise | noisy | mean 3×3 | median 3×3 | mean 5×5 | median 5×5 |
|---|---|---|---|---|---|
| diffuse | 26.1 | **12.5** | 13.5 | 15.1 | 14.1 |
| impulse (salt & pepper) | 14.4 | 9.8 | **7.1** | 14.1 | 11.5 |

The mean filter wins on diffuse noise and the median filter on impulse noise, as theory predicts. Larger windows blur detail more than they remove noise.

**Why "sum the two opposite Sobel images" works only in 8 bit:** in floating point, ∇ and −∇ cancel exactly. In 8-bit images, negative responses clip to 0, so each direction keeps one side of every edge, and clip(g) + clip(−g) = |g|.

## Notes

- Ex. 6 uses φ = 1.21213° as given on the assignment sheet.
- Ex. 5 needs the GCPs measured on the images: `python ex05_rectification.py --measure a` opens the image so you can click the 16 points. `--selftest` checks the solver on synthetic data.
- The course images are not included (see `data/README.md`).
