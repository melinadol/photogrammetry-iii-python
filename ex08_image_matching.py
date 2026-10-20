"""Exercise 8 – Image matching with the correlation coefficient.

For a distinct pixel (i, j) of the left image a w×w reference window is moved
inside an s×s search area of the right image around an initial estimate
(i0', j0'). At each of the (s − w + 1)² positions the correlation coefficient

    ρ = σ_fg / (σ_f σ_g)

is computed; the maximum gives the homologous pixel (i', j'). Sub-pixel
position: fit ρ = a i² + b j² + c ij + d i + e j + f (elliptic paraboloid) to
the 5×5 values around the maximum and take its stationary point.

Convention: i = column, j = row (as on the assignment sheets).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from photo3 import OUT, load_gray


def rho(f, g):
    """Correlation coefficient of two equal-size windows (written out)."""
    n = f.size
    fm, gm = f.mean(), g.mean()
    sfg = (f * g).sum() - n * fm * gm
    sff = (f * f).sum() - n * fm ** 2
    sgg = (g * g).sum() - n * gm ** 2
    return sfg / np.sqrt(sff * sgg) if sff > 0 and sgg > 0 else np.nan


def match(left, right, i, j, i0, j0, w=9, s=21):
    h, hs = w // 2, s // 2
    f = left[j - h:j + h + 1, i - h:i + h + 1]
    n = s - w + 1
    R = np.full((n, n), np.nan)
    for dj in range(n):
        for di in range(n):
            jj, ii = j0 - hs + h + dj, i0 - hs + h + di        # centre of the window
            g = right[jj - h:jj + h + 1, ii - h:ii + h + 1]
            if g.shape == f.shape:
                R[dj, di] = rho(f, g)
    dj, di = np.unravel_index(np.nanargmax(R), R.shape)
    ib, jb = i0 - hs + h + di, j0 - hs + h + dj
    return R, (ib, jb), (di, dj)


def subpixel(R, di, dj, half=2):
    js, is_ = np.mgrid[-half:half + 1, -half:half + 1]
    sl = R[dj - half:dj + half + 1, di - half:di + half + 1]
    if sl.shape != js.shape or np.isnan(sl).any():
        return None
    I, J, P = is_.ravel(), js.ravel(), sl.ravel()
    A = np.column_stack([I ** 2, J ** 2, I * J, I, J, np.ones_like(I)])
    a, b, c, d, e, _ = np.linalg.lstsq(A, P, rcond=None)[0]
    # ∂ρ/∂i = 2a i + c j + d = 0,  ∂ρ/∂j = c i + 2b j + e = 0
    sol = np.linalg.solve([[2 * a, c], [c, 2 * b]], [-d, -e])
    return sol  # (Δi, Δj) relative to the integer maximum


def global_shift(L, R, max_shift=8):
    """Initial estimate: the integer shift that best correlates the two images overall."""
    best, arg = -2, (0, 0)
    H, W = L.shape
    m = max_shift
    for dj in range(-m, m + 1):
        for di in range(-m, m + 1):
            f = L[m:H - m, m:W - m]
            g = R[m + dj:H - m + dj, m + di:W - m + di]
            r = rho(f, g)
            if r > best:
                best, arg = r, (di, dj)
    return arg, best


for pair, refs in (("8_1", [(23, 15), (41, 32), (31, 44)]),
                   ("8_2", [(36, 42), (46, 38), (40, 36)])):
    L, Rimg = load_gray(f"{pair}a.tif"), load_gray(f"{pair}b.tif")
    print(f"\n=== {pair}a ↔ {pair}b  ({L.shape[1]}×{L.shape[0]} px)")
    # self-test: matching a window with itself must give ρ = 1 at the same pixel
    Rs, best, _ = match(L, L, *refs[0], *refs[0], w=9, s=21)
    print(f"self-test at {refs[0]}: max ρ = {np.nanmax(Rs):.4f} at {tuple(int(v) for v in best)}")
    (si, sj), sr = global_shift(L, Rimg)
    print(f"initial estimate: global shift (Δi, Δj) = ({si}, {sj}), ρ = {sr:.3f}")
    for (i, j) in refs:
        for w, s in ((9, 21), (11, 21)):
            R, (ib, jb), (di, dj) = match(L, Rimg, i, j, i + si, j + sj, w=w, s=s)
            sp = subpixel(R, di, dj)
            edge = di in (0, R.shape[1] - 1) or dj in (0, R.shape[0] - 1)
            txt = f"sub-pixel ({ib + sp[0]:.2f}, {jb + sp[1]:.2f})" if sp is not None else "sub-pixel n/a"
            print(f"  ({i:2d},{j:2d}) w={w:2d} s={s}: ρmax = {np.nanmax(R):.4f} at ({ib},{jb})  {txt}"
                  f"{'  ⚠ max on the border of the search area' if edge else ''}")
    # figure for the first reference pixel
    i, j = refs[0]
    R, (ib, jb), _ = match(L, Rimg, i, j, i + si, j + sj, w=9, s=21)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    axs[0].imshow(L, cmap="gray"); axs[0].plot(i, j, "r+", ms=12); axs[0].set_title(f"{pair}a, ref ({i},{j})", fontsize=9)
    axs[1].imshow(Rimg, cmap="gray"); axs[1].plot(ib, jb, "r+", ms=12); axs[1].set_title(f"{pair}b, match ({ib},{jb})", fontsize=9)
    im = axs[2].imshow(R, cmap="viridis"); axs[2].set_title("ρ over the search positions", fontsize=9)
    fig.colorbar(im, ax=axs[2], fraction=0.046)
    for ax in axs: ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT / f"ex08_{pair}_correlation.png", dpi=130)
