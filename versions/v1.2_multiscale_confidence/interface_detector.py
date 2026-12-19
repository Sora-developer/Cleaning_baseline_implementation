"""
Batch oil/water interface detector v2 (classical, no deep learning).

Pipeline per image: grayscale -> CLAHE -> specular-highlight removal
  -> ROI strip -> blur -> row-median profile I(y) -> adaptive search window
  -> interface row y* (step-fit, gradient, or multi-scale gradient)
  -> pixel->mL (polynomial graduation calibration) -> water % + confidence.

Input can be a .zip, a folder, or a single image.  Output: results.csv,
results.json and one overlay PNG per image in --outdir.

Per-image settings come from a JSON config (see --config); anything missing
falls back to the "default" entry, then to automatic guesses.

Examples
--------
# 1) zip in, auto ROI, no calibration (approximate, linear in pixels)
python interface_detector.py ../../data/sample_images --outdir results

# 2) with a hand-written config (ROI / calibration / search per image)
python interface_detector.py ../../data/sample_images --config cfg.json --outdir results

Config format (cfg.json); keys are image file names (basename) or "default":
{
  "default": {"total_ml": 100, "lower_phase": "water", "method": "step",
              "calib_degree": 2, "clahe": true, "despeckle": true,
              "auto_search": true},
  "salmari_torch_01.jpg": {
      "roi": [770, 380, 880, 1700],
      "calib": [[372, 100], [487, 90], [590, 80]],
      "search": [380, 1650]
  }
}
"""
import argparse
import csv
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import savgol_filter

import matplotlib
matplotlib.use("Agg")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULTS = dict(total_ml=100.0, lower_phase="water", method="step", blur=1.5,
                calib_degree=2, clahe=True, despeckle=True, auto_search=True)
SCALES = (1, 2, 4, 8)


# ---------------------------------------------------------------- helpers
def parabolic_refine(arr, i):
    if i <= 0 or i >= len(arr) - 1:
        return float(i)
    a, b, c = arr[i - 1], arr[i], arr[i + 1]
    denom = a - 2 * b + c
    if abs(denom) < 1e-12:
        return float(i)
    return i + 0.5 * (a - c) / denom


def enhance_contrast(gray):
    """CLAHE for local contrast enhancement."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(np.clip(gray, 0, 255).astype(np.uint8))


def remove_reflections(gray):
    """Morphological opening to remove small specular highlights."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(np.clip(gray, 0, 255).astype(np.uint8),
                            cv2.MORPH_OPEN, kernel)


def preprocess(gray, clahe=True, despeckle=True):
    """Apply the enabled preprocessing steps; returns float32 in 0..255."""
    out = gray
    if clahe:
        out = enhance_contrast(out)
    if despeckle:
        out = remove_reflections(out)
    return out.astype(np.float32)


def row_profile(gray, x0, x1, blur_sigma):
    strip = gaussian_filter(gray[:, x0:x1], blur_sigma)
    return np.median(strip, axis=1) / 255.0


def smooth(prof, win=21, order=3):
    win = min(win, len(prof) - (1 - len(prof) % 2))
    win += (win % 2 == 0)
    return savgol_filter(prof, win, order)


def step_fit(prof, margin=5):
    """argmin_k SSE of a two-constant fit (1-D Otsu)."""
    n = len(prof)
    c1, c2 = np.cumsum(prof), np.cumsum(prof ** 2)
    ks = np.arange(margin, n - margin)
    n1 = ks.astype(float)
    n2 = n - n1
    s1, s2 = c1[ks - 1], c1[-1] - c1[ks - 1]
    q1, q2 = c2[ks - 1], c2[-1] - c2[ks - 1]
    sse = (q1 - s1 ** 2 / n1) + (q2 - s2 ** 2 / n2)
    j = int(np.argmin(sse))
    return parabolic_refine(sse, j) + margin, sse, s1[j] / n1[j], s2[j] / n2[j]


def gradient_peak(prof):
    g = np.gradient(smooth(prof))
    j = int(np.argmax(np.abs(g)))
    return parabolic_refine(np.abs(g), j), g


def multi_scale_interface(prof, scales=SCALES):
    """|gradient| of the profile at several Gaussian scales, fused with
    weights 1/s (finer scales weigh more)."""
    responses = [np.abs(np.gradient(gaussian_filter1d(prof, s))) for s in scales]
    weights = np.array([1.0 / s for s in scales])
    return np.average(responses, axis=0, weights=weights)


def multiscale_peak(prof, margin=5):
    """Interface = peak of the fused response (edge samples ignored, since
    large-scale smoothing is unreliable at the profile ends)."""
    fused = multi_scale_interface(prof)
    m = min(margin, len(fused) // 4)
    j = int(np.argmax(fused[m:len(fused) - m])) + m
    return parabolic_refine(fused, j), fused


def compute_confidence(prof, interface_idx, method="step"):
    """Confidence score in 0..1 (heuristic scaling, not a probability)."""
    interface_idx = int(np.clip(interface_idx, 1, len(prof) - 1))
    if method == "step":
        top, bot = prof[:interface_idx], prof[interface_idx:]
        separation = abs(top.mean() - bot.mean())
        pooled_std = np.sqrt((top.var() + bot.var()) / 2)
        return float(min(1.0, separation / (pooled_std + 1e-9) / 5.0))
    g = np.gradient(smooth(prof))
    peak = np.abs(g[interface_idx])
    noise = np.median(np.abs(g))
    return float(min(1.0, peak / (noise + 1e-9) / 10.0))


def auto_search_window(prof, margin_frac=0.1):
    """Search range (offsets into prof) around the rows with the most
    gradient activity (top quartile of |dI/dy|), padded by margin_frac."""
    g = np.abs(np.gradient(smooth(prof)))
    active = g > np.percentile(g, 75)
    if active.any():
        ymin, ymax = np.where(active)[0][[0, -1]]
        margin = int(margin_frac * len(prof))
        return max(0, ymin - margin), min(len(prof), ymax + margin)
    return 0, len(prof)


def fwhm_of_peak(absg, j):
    half = absg[j] / 2
    l = j
    while l > 0 and absg[l] > half:
        l -= 1
    r = j
    while r < len(absg) - 1 and absg[r] > half:
        r += 1
    return float(r - l)


def fit_calibration_curve(calib_points, degree=2):
    """Polynomial pixel->mL fit when >= 3 points, else linear interpolation."""
    pts = sorted(calib_points)
    ys = np.array([p[0] for p in pts], float)
    ml = np.array([p[1] for p in pts], float)
    if len(pts) >= 3:
        coeffs = np.polyfit(ys, ml, min(degree, len(pts) - 1))
        return np.poly1d(coeffs)
    return lambda y: np.interp(y, ys, ml)


def make_px_to_ml(calib_points, degree=2):
    """Return f(y) -> (mL, extrapolated?).  Outside the calibrated rows the
    curve is continued linearly from its end slope (a polynomial would
    diverge).  f.monotonic says whether the fitted curve is monotonic."""
    curve = fit_calibration_curve(calib_points, degree)
    ys = np.array(sorted(p[0] for p in calib_points), float)
    lo, hi = ys[0], ys[-1]
    d = 0.05 * (hi - lo)

    def f(y):
        if lo <= y <= hi:
            return float(curve(y)), False
        if y < lo:
            slope = (float(curve(lo + d)) - float(curve(lo))) / d
            return float(curve(lo)) + slope * (y - lo), True
        slope = (float(curve(hi)) - float(curve(hi - d))) / d
        return float(curve(hi)) + slope * (y - hi), True

    grid = np.diff([float(curve(v)) for v in np.linspace(lo, hi, 200)])
    f.monotonic = bool(np.all(grid >= 0) or np.all(grid <= 0))
    return f


# ------------------------------------------------------- automatic guesses
def auto_roi(gray, blur=3.0):
    """Guess a narrow vertical strip down the tube centre.

    The tube's upper part is dark (dark oil / graduated sleeve) and clearly
    darker than wall, hand and phone.  We find the darkest column band in the
    upper third of the image, centre a narrow strip on it, and use the rows
    from just below the top to ~80% of the height (above the bench).
    Heuristic only: check the overlay PNGs, and override with a config ROI
    when it misses.
    """
    h, w = gray.shape
    g = gaussian_filter(gray, blur)
    band = g[int(0.15 * h):int(0.30 * h), :].mean(axis=0)
    band = gaussian_filter1d(band, max(3, w // 200))
    thr = band.min() + 0.35 * (np.percentile(band, 90) - band.min())
    dark = band < thr
    # longest contiguous dark run that contains/near the global minimum
    c = int(np.argmin(band))
    l = r = c
    while l > 0 and dark[l - 1]:
        l -= 1
    while r < w - 1 and dark[r + 1]:
        r += 1
    cx = 0.5 * (l + r)
    half = max(6, int(0.012 * w))
    return (int(cx - half), int(0.05 * h), int(cx + half), int(0.80 * h))


# --------------------------------------------------------------- detection
def detect(gray, cfg):
    roi = cfg.get("roi") or auto_roi(gray)          # ROI guess uses raw gray
    roi_auto = not cfg.get("roi")
    x0, _, x1, _ = roi
    h = gray.shape[0]
    calib = [tuple(map(float, c)) for c in cfg["calib"]] if cfg.get("calib") else None
    explicit = bool(cfg.get("search"))
    if explicit:
        base = cfg["search"]
    elif calib:
        base = (min(c[0] for c in calib), max(c[0] for c in calib))
    else:
        base = (roi[1], roi[3])
    bmin, bmax = int(max(0, base[0])), int(min(h, base[1]))
    if bmax - bmin < 20:
        raise ValueError("search window too small")

    proc = preprocess(gray, cfg["clahe"], cfg["despeckle"])
    prof_full = row_profile(proc, x0, x1, cfg["blur"])
    notes = []
    ymin, ymax = bmin, bmax
    if cfg["auto_search"] and not explicit:
        a_, b_ = auto_search_window(prof_full[bmin:bmax])
        if b_ - a_ >= 20:
            ymin, ymax = bmin + a_, bmin + b_
        else:
            notes.append("auto search window too small; using full range")
    prof = prof_full[ymin:ymax]

    method = cfg["method"]
    if method == "step":
        k, _, mu_t, mu_b = step_fit(smooth(prof))
        j = int(np.clip(round(k), 1, len(prof) - 1))
        g = np.gradient(smooth(prof))
        width = fwhm_of_peak(np.abs(g), int(np.argmax(np.abs(g))))
    elif method == "gradient":
        k, g = gradient_peak(prof)
        j = int(np.clip(round(k), 1, len(prof) - 1))
        mu_t, mu_b = prof[:j].mean(), prof[j:].mean()
        width = fwhm_of_peak(np.abs(g), j)
    else:                                            # multiscale
        k, fused = multiscale_peak(prof)
        j = int(np.clip(round(k), 1, len(prof) - 1))
        mu_t, mu_b = prof[:j].mean(), prof[j:].mean()
        width = fwhm_of_peak(fused, int(np.clip(round(k), 0, len(fused) - 1)))
    y_star = ymin + k

    sd = np.sqrt(0.5 * (prof[:j].var() + prof[j:].var())) + 1e-9
    contrast = abs(mu_t - mu_b) / sd
    confidence = compute_confidence(prof, j, "step" if method == "step" else "gradient")

    total = float(cfg["total_ml"])
    if calib:
        f = make_px_to_ml(calib, int(cfg["calib_degree"]))
        v_lower, extrap = f(y_star)
        if extrap:
            notes.append("extrapolated outside calibration")
        if not f.monotonic:
            notes.append("calibration curve is not monotonic (check points/degree)")
        unc_ml = abs(f(y_star + width / 2)[0] - f(y_star - width / 2)[0]) / 2
    else:
        # no graduations: linear-in-pixels over the full tube extent (not the
        # adaptive window).  APPROXIMATE only -- the tube is conical.
        v_lower = total * (bmax - y_star) / (bmax - bmin)
        unc_ml = total * (width / 2) / (bmax - bmin)
        notes.append("no calibration: linear-in-pixels estimate")
    v_lower = float(np.clip(v_lower, 0, total))
    v_upper = total - v_lower
    v_water = v_lower if cfg["lower_phase"] == "water" else v_upper

    if contrast < 3 or width > 0.15 * len(prof):
        notes.append("low contrast / broad transition (emulsion? bad ROI?)")
    if confidence < 0.3:
        notes.append("low confidence")
    if roi_auto:
        notes.append("auto ROI")

    res = dict(
        interface_row_px=round(float(y_star), 2),
        lower_phase_ml=round(v_lower, 2),
        upper_phase_ml=round(v_upper, 2),
        water_pct=round(100 * v_water / total, 2),
        water_pct_uncertainty=round(100 * unc_ml / total, 2),
        transition_width_px=round(width, 1),
        contrast_snr=round(float(contrast), 2),
        confidence=round(confidence, 3),
        method=cfg["method"],
        roi=list(map(int, roi)),
        search=[int(ymin), int(ymax)],
        notes="; ".join(notes),
    )
    extras = dict(prof=prof, ys=np.arange(ymin, ymax), roi=roi, calib=calib,
                  y_star=y_star, v_lower=v_lower, water_pct=res["water_pct"])
    return res, extras


# ----------------------------------------------------------- visualisation
def save_overlay(img, ex, out_path, title):
    import matplotlib.pyplot as plt
    x0, y0, x1, y1 = ex["roi"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 8))
    ax[0].imshow(img)
    ax[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                  ec="cyan", lw=1.5))
    ax[0].axhline(ex["y_star"], color="lime", lw=1.5)
    ax[0].axhspan(ex["ys"][0], ex["ys"][-1], color="yellow", alpha=0.08)
    for yy, v in (ex["calib"] or []):
        ax[0].plot([x1 + 5], [yy], "r<", ms=4)
        ax[0].text(x1 + 15, yy, f"{v:g}", color="red", fontsize=7, va="center")
    ax[0].set_title(title, fontsize=9)
    ax[0].axis("off")
    ax[1].plot(ex["prof"], ex["ys"], label="I(y) row-median")
    ax[1].plot(smooth(ex["prof"]), ex["ys"], "--", label="smoothed")
    ax[1].axhline(ex["y_star"], color="lime", label="interface")
    ax[1].invert_yaxis()
    ax[1].set_xlabel("intensity (0-1)")
    ax[1].set_ylabel("row (px)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ input
def collect_images(src, workdir):
    """Return list of (name, path). Zip is extracted safely into workdir."""
    src = Path(src)
    if src.is_dir():
        files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    elif src.suffix.lower() == ".zip":
        files = []
        root = Path(workdir).resolve()
        with zipfile.ZipFile(src) as z:
            for m in z.infolist():
                p = Path(m.filename)
                if (m.is_dir() or p.suffix.lower() not in IMG_EXT
                        or "__MACOSX" in p.parts or p.name.startswith("._")):
                    continue
                dest = (root / m.filename).resolve()
                if root not in dest.parents:          # zip-slip guard
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as fi, open(dest, "wb") as fo:
                    fo.write(fi.read())
                files.append(dest)
        files.sort()
    else:
        files = [src]
    return [(p.name, p) for p in files]


def load_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")   # honour phone rotation
    return img, np.asarray(img.convert("L"), dtype=np.float32)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help=".zip, folder, or single image")
    ap.add_argument("--config", help="JSON with per-image settings")
    ap.add_argument("--method", choices=["step", "gradient", "multiscale"])
    ap.add_argument("--calib-degree", type=int,
                    help="polynomial degree for calibration fit (default 2)")
    ap.add_argument("--no-clahe", dest="clahe", action="store_const", const=False)
    ap.add_argument("--no-despeckle", dest="despeckle", action="store_const",
                    const=False, help="skip morphological reflection removal")
    ap.add_argument("--no-auto-search", dest="auto_search", action="store_const",
                    const=False, help="use the full calibrated/ROI range as window")
    ap.add_argument("--blur", type=float)
    ap.add_argument("--total-ml", type=float)
    ap.add_argument("--lower-phase", choices=["water", "oil"])
    ap.add_argument("--outdir", default="batch_results")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cfg_all = {}
    if args.config and Path(args.config).exists():
        cfg_all = json.loads(Path(args.config).read_text())
    cli = {k: v for k, v in dict(method=args.method, blur=args.blur,
                                 total_ml=args.total_ml,
                                 lower_phase=args.lower_phase,
                                 calib_degree=args.calib_degree, clahe=args.clahe,
                                 despeckle=args.despeckle,
                                 auto_search=args.auto_search).items()
           if v is not None}

    rows, failed = [], []
    with tempfile.TemporaryDirectory() as tmp:
        items = collect_images(args.input, tmp)
        if not items:
            sys.exit("no images found")
        print(f"{len(items)} image(s)")
        for name, path in items:
            try:
                img, gray = load_image(path)
                cfg = {**DEFAULTS, **cfg_all.get("default", {}),
                       **cfg_all.get(name, {}), **cli}
                res, ex = detect(gray, cfg)
                title = (f"{name}\ninterface y={ex['y_star']:.0f}px | "
                         f"lower {ex['v_lower']:.1f} mL | water {ex['water_pct']:.1f}%")
                save_overlay(img, ex, outdir / f"{Path(name).stem}_result.png", title)
                rows.append(dict(image=name, **res))
                print(f"  {name}: water {res['water_pct']}% "
                      f"+/-{res['water_pct_uncertainty']}  conf={res['confidence']}"
                      f"  {('[' + res['notes'] + ']') if res['notes'] else ''}")
            except Exception as e:                    # one bad image must not stop the batch
                failed.append((name, str(e)))
                print(f"  {name}: FAILED - {e}")

    if rows:
        with open(outdir / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        (outdir / "results.json").write_text(json.dumps(rows, indent=2))
    print(f"\nsaved {len(rows)} result(s) to {outdir}/  ({len(failed)} failed)")


if __name__ == "__main__":
    main()
