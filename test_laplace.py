import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from laplace_inpainting import inpaint_gauss_seidel, inpaint_jacobi


def make_test_image(h=240, w=320):
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.float64)

    # cer gradient
    t = y / float(h)
    img[:, :, 0] = 60 + 130 * t
    img[:, :, 1] = 130 + 90 * t
    img[:, :, 2] = 220 + 25 * (1 - t)

    # soare
    d = np.sqrt((x - 75) ** 2 + (y - 60) ** 2)
    sun = np.clip(1.0 - (d - 22) / 6.0, 0.0, 1.0)
    img[:, :, 0] = img[:, :, 0] * (1 - sun) + 255 * sun
    img[:, :, 1] = img[:, :, 1] * (1 - sun) + 225 * sun
    img[:, :, 2] = img[:, :, 2] * (1 - sun) + 80 * sun

    # deal verde
    hill = y > (155 + 18 * np.sin(x / 45.0))
    img[hill, 0] = 45 + 20 * np.sin(x[hill] / 15.0)
    img[hill, 1] = 145 + 25 * np.cos(y[hill] / 20.0)
    img[hill, 2] = 55

    return np.clip(img, 0.0, 255.0)


def make_mask(h, w):
    mask = np.zeros((h, w), dtype=bool)
    mask[95:140, 130:185] = True
    for x in range(40, w - 40):
        yc = int(45 + 0.45 * x)
        mask[max(0, yc - 4):min(h, yc + 5), x] = True
    return mask


def rmse_mask(orig, rec, mask):
    return float(np.sqrt(np.mean((orig[mask] - rec[mask]) ** 2)))


def psnr(orig, rec):
    mse = np.mean((orig - rec) ** 2)
    if mse == 0:
        return float("inf")
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))


if len(sys.argv) > 1:
    img = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float64)
    if max(img.shape[:2]) > 400:
        s = 400 / max(img.shape[:2])
        img = np.asarray(
            Image.fromarray(img.astype(np.uint8)).resize((int(img.shape[1] * s), int(img.shape[0] * s))),
            dtype=np.float64,
        )
else:
    img = make_test_image()

h, w, _ = img.shape
mask = make_mask(h, w)

corrupted = img.copy()
corrupted[mask] = 0.0

rez = {}
for nume, fn in [
    ("Jacobi", lambda: inpaint_jacobi(corrupted, mask, max_iter=2000, tol=2e-5)),
    ("Gauss-Seidel", lambda: inpaint_gauss_seidel(corrupted, mask, max_iter=2000, tol=2e-5)),
]:
    t0 = time.perf_counter()
    rec, err = fn()
    dt = time.perf_counter() - t0
    r = rmse_mask(img, rec, mask)
    p = psnr(img, rec)
    rez[nume] = (rec, err)
    print(f"{nume}: {len(err)} iteratii | {dt:.3f} s | RMSE={r:.2f} | PSNR={p:.2f} dB")

out_dir = Path(__file__).resolve().parent

fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6))
panouri = [
    ("Original", img),
    ("Zona lipsa", corrupted),
    ("Jacobi", rez["Jacobi"][0]),
    ("Gauss-Seidel", rez["Gauss-Seidel"][0]),
]
for ax, (titlu, im) in zip(axes, panouri):
    ax.imshow(np.clip(im, 0, 255).astype(np.uint8))
    ax.set_title(titlu, fontsize=10)
    ax.axis("off")

plt.tight_layout()
plt.savefig(out_dir / "rezultat_comparatie.png", dpi=150)
plt.close(fig)

fig2, ax2 = plt.subplots(figsize=(8, 5))
for nume in ("Jacobi", "Gauss-Seidel"):
    err = rez[nume][1]
    ax2.semilogy(range(1, len(err) + 1), err, label=f"{nume} ({len(err)} it.)", linewidth=2)

ax2.set_xlabel("Iteratii")
ax2.set_ylabel("Reziduu Laplace (scara log)")
ax2.set_title("Convergenta: Jacobi vs Gauss-Seidel")
ax2.grid(True, which="both", linestyle="--", alpha=0.4)
ax2.legend()
plt.tight_layout()
plt.savefig(out_dir / "grafic_convergenta.png", dpi=150)
plt.close(fig2)
