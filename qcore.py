"""
qcore.py  –  shared image-quality feature extraction.

Every step here is mirrored line-for-line in web/qcore.js so the website
computes exactly the same numbers as the Python training code.
Keep the two files in sync.
"""
import numpy as np
from PIL import Image

N = 256  # working resolution for features


# ----------------------------------------------------------------- loading
def load_rgb(path):
    """Decode an image file to an (H, W, 3) uint8 array."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def rgb_to_gray(rgb):
    """Integer luma, identical to PIL 'L' and to the JS version. Returns float32 in [0,1]."""
    r = rgb[..., 0].astype(np.int64)
    g = rgb[..., 1].astype(np.int64)
    b = rgb[..., 2].astype(np.int64)
    y = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16
    return (y.astype(np.float32) / 255.0)


def _area_weights(n_in, n_out):
    """(n_out, n_in) matrix: output pixel i = sum_j W[i,j]*in[j]. Pure box/area resampling."""
    W = np.zeros((n_out, n_in), dtype=np.float64)
    scale = n_in / n_out
    for i in range(n_out):
        a, b = i * scale, (i + 1) * scale
        j0, j1 = int(np.floor(a)), int(np.ceil(b))
        for j in range(j0, min(j1, n_in)):
            lo, hi = max(a, j), min(b, j + 1)
            if hi > lo:
                W[i, j] = hi - lo
        W[i] /= W[i].sum()
    return W


def resize_area(img, n=N):
    """Separable area resize of a 2-D float image to n x n (works for up- and down-sampling)."""
    h, w = img.shape
    Wy = _area_weights(h, n)
    Wx = _area_weights(w, n)
    return (Wy @ img.astype(np.float64) @ Wx.T).astype(np.float32)


def prepare(rgb):
    """rgb uint8 -> 256x256 float32 gray image."""
    return resize_area(rgb_to_gray(rgb), N)


# ----------------------------------------------------------------- helpers
def pad1(a):
    return np.pad(a, 1, mode="edge")


def box(a, k):
    """Mean filter, k x k (k odd), edge-replicate, via integral image."""
    r = k // 2
    p = np.pad(a.astype(np.float64), r, mode="edge")
    c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    c[1:, 1:] = p.cumsum(0).cumsum(1)
    h, w = a.shape
    s = c[k:k + h, k:k + w] - c[0:h, k:k + w] - c[k:k + h, 0:w] + c[0:h, 0:w]
    return (s / (k * k)).astype(np.float32)


def pct(sorted_vals, p):
    """Percentile = element at floor(p*(n-1)) of the sorted array (same rule as JS)."""
    n = sorted_vals.shape[0]
    return float(sorted_vals[int(np.floor(p * (n - 1)))])


def laplacian(I):
    P = pad1(I)
    return P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:] - 4 * I


def sobel(I):
    P = pad1(I)
    gx = (P[:-2, 2:] + 2 * P[1:-1, 2:] + P[2:, 2:]) - (P[:-2, :-2] + 2 * P[1:-1, :-2] + P[2:, :-2])
    gy = (P[2:, :-2] + 2 * P[2:, 1:-1] + P[2:, 2:]) - (P[:-2, :-2] + 2 * P[:-2, 1:-1] + P[:-2, 2:])
    return gx, gy


def immerkaer(I):
    """Fast noise-sigma estimate (Immerkaer 1996), interior pixels only."""
    c = I[1:-1, 1:-1]
    n = (I[:-2, :-2] - 2 * I[:-2, 1:-1] + I[:-2, 2:]
         - 2 * I[1:-1, :-2] + 4 * c - 2 * I[1:-1, 2:]
         + I[2:, :-2] - 2 * I[2:, 1:-1] + I[2:, 2:])
    return float(np.sqrt(np.pi / 2) * np.mean(np.abs(n)) / 6.0)


def log10s(x):
    return float(np.log10(x + 1e-7))


def border_run(profile, thr=0.04):
    """How many consecutive rows/cols from the start are almost black."""
    k = 0
    for v in profile:
        if v < thr:
            k += 1
        else:
            break
    return k


# ----------------------------------------------------------------- features
FEATURE_NAMES = [
    "mean", "std", "p01", "p05", "p50", "p95", "p99", "range", "frac_dark", "frac_bright", "entropy",
    "log_lap_var", "grad_x", "grad_y", "log_gx_gy", "grad_rel", "log_detail_var", "detail_ratio",
    "log_noise", "ls_p10", "ls_p50", "log_ls_ratio",
    "row_bottom", "row_top", "col_left", "col_right", "black_border", "bottom_minus_mid",
    "lr_symmetry", "tilt_slope_abs", "tilt_slope", "corner_mean", "corner_spread",
    "tophat_18", "tophat_30", "frac_sat", "dark_streak", "log_lap_hi",
] + [f"thumb_{i}" for i in range(64)] + [f"rowprof_{i}" for i in range(16)] + [f"colprof_{i}" for i in range(16)]


def features(I):
    """I: 256x256 float image in [0,1]. Returns 1-D float64 feature vector."""
    f = []
    v = np.sort(I.ravel())
    mean = float(I.mean())
    std = float(I.std())
    f += [mean, std, pct(v, .01), pct(v, .05), pct(v, .50), pct(v, .95), pct(v, .99)]
    f += [pct(v, .99) - pct(v, .01)]
    f += [float((I < 0.04).mean()), float((I > 0.96).mean())]
    hist = np.zeros(32)
    idx = np.minimum((I * 32).astype(np.int64), 31)
    np.add.at(hist, idx.ravel(), 1)
    pr = hist / hist.sum()
    nz = pr[pr > 0]
    f += [float(-(nz * np.log2(nz)).sum())]

    # sharpness
    L = laplacian(I)
    f += [log10s(float(L.var()))]
    gx, gy = sobel(I)
    ax, ay = float(np.abs(gx).mean()), float(np.abs(gy).mean())
    f += [ax, ay, float(np.log10((ax + 1e-6) / (ay + 1e-6)))]
    f += [float(np.sqrt(gx * gx + gy * gy).mean() / (std + 1e-3))]
    D = I - box(I, 3)
    dv = float(D.var())
    f += [log10s(dv), float(dv / (I.var() + 1e-6))]

    # noise
    f += [log10s(immerkaer(I))]
    S = np.sqrt(np.maximum(box(I * I, 7) - box(I, 7) ** 2, 0))
    s = np.sort(S.ravel())
    p10, p50 = pct(s, .10), pct(s, .50)
    f += [p10, p50, float(np.log10((p10 + 1e-4) / (p50 + 1e-4)))]

    # framing / cut-off
    rows = I.mean(1)
    cols = I.mean(0)
    k = N // 10
    f += [float(rows[-k:].mean()), float(rows[:k].mean()), float(cols[:k].mean()), float(cols[-k:].mean())]
    runs = [border_run(rows), border_run(rows[::-1]), border_run(cols), border_run(cols[::-1])]
    f += [max(runs) / N]
    f += [float(rows[3 * N // 4:].mean() - rows[N // 4:3 * N // 4].mean())]

    # symmetry / tilt
    a = I - mean
    b = a[:, ::-1]
    f += [float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))]
    ys, cx = [], []
    xs = np.arange(N, dtype=np.float64)
    for y in range(int(N * 0.3), int(N * 0.7)):
        w = I[y].astype(np.float64) ** 2
        sw = w.sum()
        if sw > 1e-6:
            ys.append(y)
            cx.append((w * xs).sum() / sw)
    if len(ys) > 2:
        yy = np.array(ys, dtype=np.float64)
        cc = np.array(cx)
        ym, cm = yy.mean(), cc.mean()
        slope = float(((yy - ym) * (cc - cm)).sum() / (((yy - ym) ** 2).sum() + 1e-9))
    else:
        slope = 0.0
    f += [abs(slope), slope]
    c = 24
    corners = [I[:c, :c].mean(), I[:c, -c:].mean(), I[-c:, :c].mean(), I[-c:, -c:].mean()]
    f += [float(np.mean(corners)), float(max(corners) - min(corners))]

    # artefacts / metal
    H = I - box(I, 9)
    f += [float((H > 0.18).mean()), float((H > 0.30).mean()), float((I > 0.985).mean()), float((H < -0.25).mean())]
    f += [log10s(float((L * L > 0.05).mean()))]

    # layout: 8x8 thumbnail and 16-bin row / column profiles (block means)
    f += I.reshape(8, 32, 8, 32).mean(axis=(1, 3)).ravel().astype(np.float64).tolist()
    f += rows.reshape(16, 16).mean(1).astype(np.float64).tolist()
    f += cols.reshape(16, 16).mean(1).astype(np.float64).tolist()
    return np.array(f, dtype=np.float64)


# ----------------------------------------------------------------- explanation maps
def explain_map(I, defect):
    """Coarse 'where is the problem' map in [0,1] (same as JS). Global defects return None."""
    if defect in ("blur", "motion"):
        L = laplacian(I)
        e = box(L * L, 15)
        tissue = box(I, 15) > 0.08
        m = 1.0 - e / (np.percentile(e, 95) + 1e-9)
        m = np.clip(m, 0, 1) * tissue
        return m
    if defect == "noise":
        D = I - box(I, 3)
        return np.clip(box(np.abs(D), 9) / (np.percentile(box(np.abs(D), 9), 99) + 1e-9), 0, 1)
    if defect in ("artefact", "metal", "streak"):
        H = np.abs(I - box(I, 9))
        return np.clip(box((H > 0.18).astype(np.float32), 7) * 3, 0, 1)
    return None
