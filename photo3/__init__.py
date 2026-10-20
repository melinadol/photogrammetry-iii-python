"""Shared helpers for the Photogrammetry III exercises."""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def load_gray(name):
    """Load an image from data/ as float64 grey values 0..255."""
    path = DATA / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Copy the course files into data/ (see data/README.md).")
    return np.asarray(Image.open(path).convert("L"), dtype=float)


def load_rgb(name):
    return np.asarray(Image.open(DATA / name).convert("RGB"), dtype=float)


def save(img, name, quality=90):
    """Save a float image (clipped to 0..255) into outputs/."""
    arr = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(OUT / name, quality=quality)
    return OUT / name


def rotation_matrix(omega, phi, kappa):
    """R(ω, φ, κ) as written on the assignment sheets (angles in radians).

    R maps object-space vectors to the image system:  [x-xo, y-yo, -c] = (1/k) R [X-Xo, Y-Yo, Z-Zo].
    """
    cw, sw = np.cos(omega), np.sin(omega)
    cf, sf = np.cos(phi), np.sin(phi)
    ck, sk = np.cos(kappa), np.sin(kappa)
    return np.array([
        [cf * ck,  cw * sk + sw * sf * ck, sw * sk - cw * sf * ck],
        [-cf * sk, cw * ck - sw * sf * sk, sw * ck + cw * sf * sk],
        [sf,       -sw * cf,               cw * cf],
    ])


def convolve(img, kernel):
    """2D convolution written from scratch (zero padding, 'same' size).

    True convolution: the kernel is flipped, exactly as in the definition
    g(r, c) = Σ Σ f(r - u, c - v) w(u, v).
    """
    k = np.flipud(np.fliplr(np.asarray(kernel, float)))
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, kh - 1 - ph), (pw, kw - 1 - pw)))
    out = np.zeros_like(img, dtype=float)
    for u in range(kh):          # loop over the kernel, not the pixels: fast enough
        for v in range(kw):
            out += k[u, v] * padded[u:u + img.shape[0], v:v + img.shape[1]]
    return out
