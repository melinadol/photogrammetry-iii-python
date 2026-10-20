"""Exercise 5 – Digital rectification of a façade (2D projective transformation).

Images Ph3_5a / Ph3_5b show a planar façade with 16 control points (GCP) of
known façade coordinates X, Y (data/ph3_5a_b_gcp.txt). The 8-parameter
projective transformation

    X = (a1 x + a2 y + a3) / (c1 x + c2 y + 1)
    Y = (b1 x + b2 y + b3) / (c1 x + c2 y + 1)

is solved by least squares (linear solution, then Gauss–Newton on the X, Y
residuals). σ0 and the residuals vX, vY are reported, check points can be held
out, and the image is resampled to the chosen ground pixel (bilinear).

Ground pixel for 1:50 with printed pixel ≤ 150 µm → ≤ 7.5 mm (we use 5 mm).

Usage
  python ex05_rectification.py --measure a      # click the 16 GCPs on Ph3_5a, saves data/ex05_meas_a.txt
  python ex05_rectification.py a                # adjust + rectify with all points
  python ex05_rectification.py a --check 4 9 15 # hold out points 4, 9, 15 as check points
  python ex05_rectification.py --selftest       # verify the solver on synthetic data
"""
import argparse

import numpy as np

from photo3 import DATA, OUT, load_gray, save


def projective(params, xy):
    a1, a2, a3, b1, b2, b3, c1, c2 = params
    x, y = xy[:, 0], xy[:, 1]
    den = c1 * x + c2 * y + 1
    return np.column_stack([(a1 * x + a2 * y + a3) / den, (b1 * x + b2 * y + b3) / den])


def solve_projective(xy, XY, iters=10):
    """Least-squares 2D projective transformation image (x,y) → object (X,Y)."""
    n = len(xy)
    x, y = xy[:, 0], xy[:, 1]
    X, Y = XY[:, 0], XY[:, 1]
    # linear form: a1x + a2y + a3 − c1xX − c2yX = X  (same for Y)
    A = np.zeros((2 * n, 8)); L = np.zeros(2 * n)
    A[0::2] = np.column_stack([x, y, np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n), -x * X, -y * X])
    A[1::2] = np.column_stack([np.zeros(n), np.zeros(n), np.zeros(n), x, y, np.ones(n), -x * Y, -y * Y])
    L[0::2], L[1::2] = X, Y
    p = np.linalg.lstsq(A, L, rcond=None)[0]
    # Gauss–Newton on the true (non-linear) residuals in object space
    for _ in range(iters):
        F = projective(p, xy).ravel()
        J = np.empty((2 * n, 8)); h = 1e-7
        for k in range(8):
            dp = np.zeros(8); dp[k] = h * max(1, abs(p[k]))
            J[:, k] = (projective(p + dp, xy).ravel() - F) / dp[k]
        dx = np.linalg.lstsq(J, XY.ravel() - F, rcond=None)[0]
        p += dx
        if np.abs(dx).max() < 1e-12:
            break
    v = projective(p, xy) - XY
    dof = 2 * n - 8
    s0 = np.sqrt((v ** 2).sum() / dof) if dof > 0 else np.nan
    return p, v, s0


def rectify(img, p, xy_extent, pixel):
    """Indirect resampling: for every output pixel find (x, y) with the inverse transform."""
    a1, a2, a3, b1, b2, b3, c1, c2 = p
    H = np.array([[a1, a2, a3], [b1, b2, b3], [c1, c2, 1.0]])
    Hinv = np.linalg.inv(H)
    (X0, X1), (Y0, Y1) = xy_extent
    Xs = np.arange(X0, X1, pixel); Ys = np.arange(Y1, Y0, -pixel)   # north/up first row
    GX, GY = np.meshgrid(Xs, Ys)
    q = np.stack([GX, GY, np.ones_like(GX)], -1) @ Hinv.T
    col, row = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
    out = np.full(GX.shape, 255.0)
    ok = (col >= 0) & (row >= 0) & (col < img.shape[1] - 1) & (row < img.shape[0] - 1)
    c0, r0 = np.floor(col[ok]).astype(int), np.floor(row[ok]).astype(int)
    b, a = col[ok] - c0, row[ok] - r0
    out[ok] = ((1 - a) * (1 - b) * img[r0, c0] + (1 - a) * b * img[r0, c0 + 1]
               + a * (1 - b) * img[r0 + 1, c0] + a * b * img[r0 + 1, c0 + 1])
    return out


def measure(which):
    import matplotlib.pyplot as plt
    img = load_gray(f"ph3_5{which}.jpg")
    gcp = np.loadtxt(DATA / "ph3_5a_b_gcp.txt")
    pts = []
    plt.imshow(img, cmap="gray")
    for pid in gcp[:, 0].astype(int):
        plt.title(f"Click GCP {pid} (right-click to skip it)")
        click = plt.ginput(1, timeout=0, mouse_add=1, mouse_pop=None, mouse_stop=3)
        if click:
            pts.append((pid, *click[0])); plt.plot(*click[0], "r+"); plt.text(*click[0], str(pid), color="r")
    np.savetxt(DATA / f"ex05_meas_{which}.txt", pts, fmt=["%d", "%.2f", "%.2f"],
               header="id col row  (pixels, measured on the image)")
    print(f"saved {len(pts)} measurements to data/ex05_meas_{which}.txt")


def report(which, check):
    img = load_gray(f"ph3_5{which}.jpg")
    gcp = np.loadtxt(DATA / "ph3_5a_b_gcp.txt")
    meas = np.loadtxt(DATA / f"ex05_meas_{which}.txt")
    ids = meas[:, 0].astype(int)
    XY = np.array([gcp[gcp[:, 0] == i, 1:3][0] for i in ids])
    xy = meas[:, 1:3]                    # (col, row); the homography absorbs the row direction
    use = ~np.isin(ids, check)
    p, v, s0 = solve_projective(xy[use], XY[use])
    print(f"image Ph3_5{which}: {use.sum()} control points, {(~use).sum()} check points")
    print(f"σ0 = {1000 * s0:.1f} mm")
    print(" id      X       Y     vX(mm)  vY(mm)")
    vall = projective(p, xy) - XY
    for k, i in enumerate(ids):
        tag = "  check" if not use[k] else ""
        print(f"{i:3d} {XY[k, 0]:7.2f} {XY[k, 1]:7.2f} {1000 * vall[k, 0]:7.1f} {1000 * vall[k, 1]:7.1f}{tag}")
    if (~use).any():
        rms = np.sqrt(np.mean(vall[~use] ** 2))
        print(f"RMS at check points: {1000 * rms:.1f} mm")
    out = rectify(img, p, ((-0.2, 7.0), (0.0, 8.0)), 0.005)
    save(out, f"ex05_rectified_{which}.png")
    print(f"rectified image (5 mm pixels): outputs/ex05_rectified_{which}.png")


def selftest():
    rng = np.random.default_rng(0)
    gcp = np.loadtxt(DATA / "ph3_5a_b_gcp.txt")
    true = np.array([180.0, 12.0, 90.0, -8.0, 175.0, 60.0, 0.004, -0.002])  # object → image params
    H = np.array([[true[0], true[1], true[2]], [true[3], true[4], true[5]], [true[6], true[7], 1]])
    q = np.column_stack([gcp[:, 1:3], np.ones(len(gcp))]) @ H.T
    xy = q[:, :2] / q[:, 2:3] + rng.normal(0, 0.5, (len(gcp), 2))   # 0.5 px measuring noise
    p, v, s0 = solve_projective(xy, gcp[:, 1:3])
    print(f"self-test: 16 synthetic GCPs, 0.5 px noise → σ0 = {1000 * s0:.2f} mm, "
          f"max |v| = {1000 * np.abs(v).max():.2f} mm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", choices=["a", "b"])
    ap.add_argument("--measure", choices=["a", "b"])
    ap.add_argument("--check", type=int, nargs="*", default=[])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.measure:
        measure(args.measure)
    elif args.image:
        report(args.image, args.check)
    else:
        ap.print_help()

    # scale check (sheet): c = 50 mm, H ≈ 10 m, prints ×3, scanned at 300 dpi
    scan_um = 25.4e3 / 300
    gsd = scan_um * 1e-6 * (10 / 0.05) / 3
    print(f"\noriginal pixel on the façade: {1000 * gsd:.1f} mm  (needed for 1:50: ≤ 7.5 mm) → "
          f"{'suitable' if gsd <= 0.0075 else 'not suitable'}")
