import numpy as np


def init_image(img, mask):
    u = np.array(img, dtype=np.float64, copy=True)
    was_2d = (u.ndim == 2)
    if was_2d:
        u = u[:, :, np.newaxis]

    m = np.asarray(mask, dtype=bool)
    if m.ndim == 3:
        m = np.any(m, axis=2)

    scale = 255.0 if u.max() > 1.0 else 1.0

    # initializam zona lipsa cu media pixelilor cunoscuti
    if np.any(m):
        known = ~m
        if np.any(known):
            u[m] = u[known].mean(axis=0)
        else:
            u[m] = 0.0

    return u, m, was_2d, scale


def neighbor_avg(u, inv_cnt):
    p = np.pad(u, ((1, 1), (1, 1), (0, 0)), mode="constant")
    s = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    return s * inv_cnt


def make_inv_count(h, w):
    ones = np.ones((h, w, 1), dtype=np.float64)
    p = np.pad(ones, ((1, 1), (1, 1), (0, 0)), mode="constant")
    cnt = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    return 1.0 / cnt


def run_laplace(img, mask, method, max_iter=500, tol=1e-4):
    u, m, was_2d, scale = init_image(img, mask)
    if not np.any(m):
        return (u[:, :, 0] if was_2d else u), []

    h, w, _ = u.shape
    inv_cnt = make_inv_count(h, w)
    erori = []

    if method == "jacobi":
        for _ in range(max_iter):
            avg = neighbor_avg(u, inv_cnt)
            err = np.sqrt(np.mean((avg[m] - u[m]) ** 2)) / scale
            erori.append(float(err))
            u[m] = avg[m]
            if err < tol:
                break
    else:
        # impartire tip tabla de sah (red-black) ca sa mearga vectorizat in numpy
        r, c = np.ogrid[:h, :w]
        red = m & (((r + c) % 2) == 0)
        black = m & (((r + c) % 2) == 1)

        for _ in range(max_iter):
            for half in (red, black):
                if np.any(half):
                    avg = neighbor_avg(u, inv_cnt)
                    u[half] = avg[half]

            avg = neighbor_avg(u, inv_cnt)
            err = np.sqrt(np.mean((avg[m] - u[m]) ** 2)) / scale
            erori.append(float(err))
            if err < tol:
                break

    u = np.clip(u, 0.0, scale)
    return (u[:, :, 0] if was_2d else u), erori


def inpaint_jacobi(img, mask, max_iter=500, tol=1e-4):
    return run_laplace(img, mask, "jacobi", max_iter=max_iter, tol=tol)


def inpaint_gauss_seidel(img, mask, max_iter=500, tol=1e-4):
    return run_laplace(img, mask, "gs", max_iter=max_iter, tol=tol)
