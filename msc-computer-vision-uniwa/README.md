# MSc coursework: Computer Vision & Photogrammetry

Assignments from the course **Computer Vision & Photogrammetry** of the **MSc in Artificial Intelligence & Visual Computing**, University of West Attica (Photogrammetry & Computer Vision Lab). MSc 2022–2024; this course 2023–24.
Code and reports by Maria Melina Dolapsaki (student ID aivc22004). Exercises 1–4 are in MATLAB, 5–6 in Python (OpenCV, NumPy). The reports are in Greek.

| # | Topic | Files | Methods |
|---|---|---|---|
| 1 | Vanishing points & vanishing line | `01_vanishing_line/` | homogeneous coordinates, lines and points by cross products, the line at infinity of a rotated square |
| 2 | Affine rectification from the vanishing line | `02_affine_rectification/` | the 4 frame corners of a photographed painting give two vanishing points by cross products; the vanishing line l∞ = (l1, l2, l3) builds H_p = [1 0 0; 0 1 0; l1 l2 l3], which restores parallelism (`imwarp`); then a shear matrix H_s corrects the remaining skew |
| 3 | Camera calibration (DLT) | `03_camera_calibration_dlt/` | DLT from 3D–2D correspondences by SVD, reprojection residuals and σ0, RQ decomposition of P into K, R and the camera centre, principal point and principal ray |
| 4 | Homography & image rectification | `04_homography_rectification/` | homography from 8 points of a tiled floor (SVD), σ0, indirect resampling of a perspective photo to an orthogonal view at 1 cm pixels ([report](04_homography_rectification/report_homography.pdf)) |
| 5 | Fundamental matrix & epipolar lines | `05_fundamental_matrix/` | manual 8-point algorithm; automatic SIFT + FLANN + Lowe ratio test (814 good matches), RANSAC (23 inliers), normalised 8-point F; epipolar lines on both images ([report](05_fundamental_matrix/report_ask5-6.pdf)) |
| 6 | Dense stereo matching | `06_dense_stereo/` | disparity maps with NCC, SAD and SSD window matching (own implementation) and OpenCV semi-global matching (SGBM), evaluated against ground truth |

## Highlights

**Homography rectification.** A photo of a tiled floor with strong perspective is rectified with a homography estimated from 8 points. Left: original. Right: rectified, so the tile joints become parallel.

<p>
<img src="04_homography_rectification/original.png" height="260" alt="original photo">
<img src="04_homography_rectification/Transformed Image- Homography.png" height="260" alt="rectified image">
</p>

**Dense stereo (Middlebury "Teddy" pair, disparity range 0–59 px).** Window-based NCC matching compared with the ground truth:

<img src="06_dense_stereo/disparmapNCC.png" width="640" alt="NCC disparity vs ground truth">

| cost function | view | MAE | RMSE |
|---|---|---|---|
| SAD | left | 20.0 | 44.1 |
| SSD | left | 19.9 | 44.2 |
| SAD | right | 16.8 | 38.7 |
| SSD | right | 16.6 | 38.6 |

(Disparities ×4 to match the ground-truth scale.) The largest errors are at occlusions and in low-texture areas, which is where semi-global matching helps.

## Notes

- `03_camera_calibration_dlt/decomposecamera.m`, `rq3.m` and `skew.m` are Peter Kovesi's MATLAB functions (*MATLAB and Octave Functions for Computer Vision and Image Processing*), included with their original copyright notice. The input point files of exercise 3 are not included.
- The stereo pair and ground truth in `06_dense_stereo/` come from the Middlebury Stereo Datasets (Scharstein & Szeliski, 2003).
- Exercise 2 needs the photo `Brueghel.jpg`, which is not included.
