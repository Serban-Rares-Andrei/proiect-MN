import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from laplace_inpainting import inpaint_gauss_seidel, inpaint_jacobi


def load_resized(path, target_w=480):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w != target_w:
        img = img.resize((target_w, int(h * target_w / w)))
    return np.asarray(img, dtype=np.float64)


def mask_contrails(h, w):
    # acopera dara principala de avion si dara mai fada de sub ea
    m = np.zeros((h, w), dtype=bool)
    for x in range(0, min(205, w)):
        y_top = int(17 + 0.085 * x)
        extra = 18 if x < 125 else 11
        m[max(0, y_top):min(h, y_top + extra), x] = True
    return m


def mask_buoy(h, w):
    # baliza alba de pe apa din dreapta barcii
    m = np.zeros((h, w), dtype=bool)
    m[182:212, 386:416] = True
    return m


def run_case(name, img, mask):
    print(f"\n--- {name} ---")
    rez = {}
    for mname, fn in [
        ("Jacobi", lambda: inpaint_jacobi(img, mask, max_iter=2000, tol=2e-5)),
        ("Gauss-Seidel", lambda: inpaint_gauss_seidel(img, mask, max_iter=2000, tol=2e-5)),
    ]:
        t0 = time.perf_counter()
        rec, err = fn()
        dt = time.perf_counter() - t0
        rez[mname] = (rec, err)
        print(f"{mname}: {len(err)} iteratii | {dt:.3f} s")
    return rez


base_dir = Path(__file__).resolve().parent

if len(sys.argv) > 1:
    img = load_resized(sys.argv[1], target_w=400)
    h, w, _ = img.shape
    mask = np.zeros((h, w), dtype=bool)
    mask[h // 3:h // 3 + 40, w // 3:w // 3 + 50] = True
    cases = [(Path(sys.argv[1]).name, img, mask)]
else:
    im1 = load_resized(base_dir / "poze" / "munti_avion.jpg")
    im2 = load_resized(base_dir / "poze" / "barca_mare.jpg")
    cases = [
        ("Munti (dara avion)", im1, mask_contrails(*im1.shape[:2])),
        ("Barca (baliza)", im2, mask_buoy(*im2.shape[:2])),
    ]

all_rez = []
for name, img, mask in cases:
    all_rez.append((name, img, mask, run_case(name, img, mask)))

# figura comparativa cu toate cazurile
n = len(all_rez)
fig, axes = plt.subplots(n, 4, figsize=(15, 3.6 * n), squeeze=False)
for row, (name, img, mask, rez) in enumerate(all_rez):
    masked_vis = img.copy()
    masked_vis[mask] = [255, 50, 50]
    panels = [
        ("Original", img),
        ("Masca", masked_vis),
        ("Jacobi", rez["Jacobi"][0]),
        ("Gauss-Seidel", rez["Gauss-Seidel"][0]),
    ]
    for col, (title, im) in enumerate(panels):
        axes[row, col].imshow(np.clip(im, 0, 255).astype(np.uint8))
        axes[row, col].set_title(title if row == 0 else "", fontsize=10)
        axes[row, col].axis("off")

plt.tight_layout()
plt.savefig(base_dir / "rezultat_comparatie.png", dpi=150)
plt.close(fig)

# grafic de convergenta (primul caz)
name0, _, _, rez0 = all_rez[0]
fig2, ax2 = plt.subplots(figsize=(8, 5))
for mname in ("Jacobi", "Gauss-Seidel"):
    err = rez0[mname][1]
    ax2.semilogy(range(1, len(err) + 1), err, label=f"{mname} ({len(err)} it.)", linewidth=2)

ax2.set_xlabel("Iteratii")
ax2.set_ylabel("Reziduu Laplace (scara log)")
ax2.set_title(f"Convergenta: Jacobi vs Gauss-Seidel ({name0})")
ax2.grid(True, which="both", linestyle="--", alpha=0.4)
ax2.legend()
plt.tight_layout()
plt.savefig(base_dir / "grafic_convergenta.png", dpi=150)
plt.close(fig2)
