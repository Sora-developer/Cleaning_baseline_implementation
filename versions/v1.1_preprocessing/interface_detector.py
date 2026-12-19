"""
Baseline oil/water interface detector (no deep learning).

Pipeline: ROI strip -> grayscale preprocessing -> blur -> row-median profile I(y)
          -> interface row y* (step-fit or gradient) -> pixel->mL via
          graduation calibration -> water %.

Examples
--------
# fully interactive (click ROI, click graduations, type their mL values)
python interface_detector.py ../../data/legacy_samples/sample_image1.jpg --interactive

# non-interactive
python interface_detector.py ../../data/legacy_samples/sample_image1.jpg --roi 770 380 880 1700 \
    --calib "372:100,487:90,590:80,715:70,830:60,950:50" \
    --search 380 1650 --total-ml 100 --lower-phase water

ROI = x0 y0 x1 y1 in pixels (a narrow strip inside the tube, away from glass
edges and graduation marks). --search = y-range (px) where the interface can
be; keep it inside the graduated region.
"""
import argparse
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import savgol_filter


# ---------------------------------------------------------------- helpers
def parabolic_refine(arr, i):
    """Sub-pixel offset of an extremum at index i via 3-point parabola."""
    if i <= 0 or i >= len(arr) - 1:
        return float(i)
    a, b, c = arr[i - 1], arr[i], arr[i + 1]
    denom = a - 2 * b + c
    if abs(denom) < 1e-12:
        return float(i)
    return i + 0.5 * (a - c) / denom


def enhance_contrast(gray):
    """Apply CLAHE for local contrast enhancement."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray.astype(np.uint8))


def remove_reflections(gray):
    """Remove small bright reflections with morphological opening."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)


def row_profile(gray, roi, blur_sigma):
    x0, y0, x1, y1 = roi
    strip = gray[y0:y1, x0:x1]
    strip = gaussian_filter(strip, blur_sigma)
    prof = np.median(strip, axis=1)             # robust to specks/droplets
    return prof / 255.0


def smooth(prof, win=21, order=3):
    win = min(win, len(prof) - (1 - len(prof) % 2))
    win += (win % 2 == 0)
    return savgol_filter(prof, win, order)


def multi_scale_interface(prof, scales=(1, 2, 4, 8)):
    """Detect interface edges at multiple smoothing scales and fuse them."""
    responses = []
    for scale in scales:
        smoothed = gaussian_filter1d(prof, scale)
        responses.append(np.abs(np.gradient(smoothed)))
    weights = np.array([1 / scale for scale in scales], dtype=float)
    return np.average(responses, axis=0, weights=weights)


def compute_confidence(prof, interface_idx, method="step"):
    """Return a confidence score in the range [0, 1]."""
    interface_idx = int(np.clip(interface_idx, 1, len(prof) - 1))
    if method == "step":
        top, bot = prof[:interface_idx], prof[interface_idx:]
        separation = abs(top.mean() - bot.mean())
        pooled_std = np.sqrt((top.var() + bot.var()) / 2)
        score = separation / (pooled_std + 1e-9) / 5.0
    else:
        g = np.gradient(smooth(prof))
        peak = np.abs(g[interface_idx])
        noise = np.median(np.abs(g))
        score = peak / (noise + 1e-9) / 10.0
    return float(np.clip(score, 0.0, 1.0))


def fit_calibration_curve(calib_points, degree=2):
    """Fit a polynomial calibration when enough points are available."""
    ys = np.array([point[0] for point in calib_points], dtype=float)
    ml = np.array([point[1] for point in calib_points], dtype=float)
    if len(calib_points) >= 3:
        coeffs = np.polyfit(ys, ml, min(degree, len(calib_points) - 1))
        return np.poly1d(coeffs)
    return lambda y: np.interp(y, ys, ml)


def auto_search_window(prof, calib, margin_frac=0.1):
    """Determine a search range around the most active gradient region."""
    g = np.abs(np.gradient(smooth(prof)))
    active = g > np.percentile(g, 75)
    if active.any():
        ymin, ymax = np.where(active)[0][[0, -1]]
        margin = int(margin_frac * len(prof))
        return max(0, ymin - margin), min(len(prof), ymax + margin)
    return 0, len(prof)


def step_fit(prof, margin=5):
    """argmin_k SSE of two-constant fit (1D Otsu). Returns (k_subpx, sse, mu_top, mu_bot)."""
    n = len(prof)
    c1 = np.cumsum(prof)
    c2 = np.cumsum(prof ** 2)
    ks = np.arange(margin, n - margin)
    n1 = ks.astype(float)
    n2 = n - n1
    s1, s2 = c1[ks - 1], c1[-1] - c1[ks - 1]
    q1, q2 = c2[ks - 1], c2[-1] - c2[ks - 1]
    sse = (q1 - s1 ** 2 / n1) + (q2 - s2 ** 2 / n2)
    j = int(np.argmin(sse))
    k = parabolic_refine(sse, j) + margin
    return k, sse, s1[j] / n1[j], s2[j] / n2[j]


def gradient_peak(prof):
    g = np.gradient(smooth(prof))
    response = multi_scale_interface(prof)
    j = int(np.argmax(response))
    return parabolic_refine(response, j), g


def fwhm_of_peak(absg, j):
    half = absg[j] / 2
    l = j
    while l > 0 and absg[l] > half:
        l -= 1
    r = j
    while r < len(absg) - 1 and absg[r] > half:
        r += 1
    return float(r - l)


def px_to_ml(y, calib):
    pts = sorted(calib)
    ys = np.array([p[0] for p in pts], float)
    ml = np.array([p[1] for p in pts], float)
    curve = fit_calibration_curve(pts)
    if y < ys[0] or y > ys[-1]:
        if len(pts) < 3:
            print(f"[warn] y={y:.1f}px is outside calibrated range "
                  f"[{ys[0]:.0f},{ys[-1]:.0f}]; extrapolating linearly")
            i = (0, 1) if y < ys[0] else (-2, -1)
            slope = (ml[i[1]] - ml[i[0]]) / (ys[i[1]] - ys[i[0]])
            return float(ml[i[0]] + slope * (y - ys[i[0]]))
    return float(curve(y))


def parse_calib(s):
    out = []
    for item in s.split(","):
        y, v = item.split(":")
        out.append((float(y), float(v)))
    if len(out) < 2:
        raise ValueError("need >= 2 calibration points")
    return out


# ------------------------------------------------------------ interactive
def interactive_setup(img):
    plt.figure(figsize=(6, 9))
    plt.imshow(img)
    plt.title("Click ROI: top-left then bottom-right (narrow strip inside tube)")
    p = plt.ginput(2, timeout=0)
    (x0, y0), (x1, y1) = p
    roi = (int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)), int(max(y0, y1)))

    plt.title("Click graduations (>=2), then press Enter")
    pts = plt.ginput(-1, timeout=0)
    plt.close()
    calib = []
    for i, (_, y) in enumerate(pts):
        v = float(input(f"mL value for click #{i + 1} (y={y:.0f}px): "))
        calib.append((float(y), v))

    ys = [c[0] for c in calib]
    search = (int(min(ys)), int(max(ys)))
    return roi, calib, search


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--calib", type=str, help='"y_px:mL,y_px:mL,..."')
    ap.add_argument("--search", type=int, nargs=2, metavar=("YMIN", "YMAX"),
                    help="row range to search; default = adaptive range within calibration")
    ap.add_argument("--method", choices=["step", "gradient"], default="step")
    ap.add_argument("--blur", type=float, default=1.5)
    ap.add_argument("--total-ml", type=float, default=100.0,
                    help="total sample volume (mL) = fill level")
    ap.add_argument("--lower-phase", choices=["water", "oil"], default="water",
                    help="which liquid is the lower phase in your protocol")
    ap.add_argument("--out", default="interface_result.png")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    gray = remove_reflections(enhance_contrast(gray))

    if args.interactive:
        roi, calib, search = interactive_setup(img)
    else:
        if not (args.roi and args.calib):
            ap.error("provide --roi and --calib, or use --interactive")
        roi, calib = tuple(args.roi), parse_calib(args.calib)
        search = tuple(args.search) if args.search else None

    x0, _, x1, _ = roi
    prof_full = row_profile(gray, (x0, 0, x1, gray.shape[0]), args.blur)
    if search is None:
        auto_min, auto_max = auto_search_window(prof_full, calib)
        calib_min = max(0, int(min(c[0] for c in calib)))
        calib_max = min(len(prof_full), int(max(c[0] for c in calib)) + 1)
        ymin = max(auto_min, calib_min)
        ymax = min(auto_max, calib_max)
        if ymax <= ymin:
            ymin, ymax = calib_min, calib_max
    else:
        ymin, ymax = search
    prof = prof_full[ymin:ymax]
    if len(prof) < 20:
        raise SystemExit("search window too small")

    # --- detect interface
    if args.method == "step":
        k, sse, mu_t, mu_b = step_fit(smooth(prof))
        y_star = ymin + k
        g = np.gradient(smooth(prof))
        j = int(np.clip(round(k), 0, len(g) - 1))
        width = fwhm_of_peak(np.abs(g), int(np.argmax(np.abs(g))))
    else:
        k, g = gradient_peak(prof)
        y_star = ymin + k
        j = int(round(k))
        mu_t, mu_b = prof[:j].mean(), prof[j:].mean()
        width = fwhm_of_peak(np.abs(g), int(round(k)))

    # --- contrast / confidence
    sd = np.sqrt(0.5 * (prof[:j].var() + prof[j:].var())) + 1e-9
    contrast = abs(mu_t - mu_b) / sd
    confidence = compute_confidence(prof, j, args.method)

    # --- volumes
    v_lower = px_to_ml(y_star, calib)               # reading from tube bottom
    v_lower = float(np.clip(v_lower, 0, args.total_ml))
    v_upper = args.total_ml - v_lower
    v_water = v_lower if args.lower_phase == "water" else v_upper
    water_pct = 100.0 * v_water / args.total_ml

    # uncertainty from transition width (px -> mL)
    ml_lo = px_to_ml(y_star - width / 2, calib)
    ml_hi = px_to_ml(y_star + width / 2, calib)
    unc_ml = abs(ml_hi - ml_lo) / 2

    res = dict(
        interface_row_px=round(float(y_star), 2),
        lower_phase_ml=round(v_lower, 2),
        upper_phase_ml=round(v_upper, 2),
        water_pct=round(water_pct, 2),
        water_pct_uncertainty=round(100 * unc_ml / args.total_ml, 2),
        transition_width_px=round(width, 1),
        contrast_snr=round(float(contrast), 2),
        interface_confidence=round(confidence, 3),
        method=args.method,
    )
    print(json.dumps(res, indent=2))
    if contrast < 3 or width > 0.15 * len(prof):
        print("[warn] low contrast or very broad transition: "
              "possible emulsion / bad ROI / bad search window")

    # --- visualisation
    fig, ax = plt.subplots(1, 2, figsize=(10, 8),
                           gridspec_kw=dict(width_ratios=[1, 1]))
    ax[0].imshow(img)
    ax[0].add_patch(plt.Rectangle((x0, roi[1]), roi[2] - x0, roi[3] - roi[1],
                                  fill=False, ec="cyan", lw=1.5))
    ax[0].axhline(y_star, color="lime", lw=1.5)
    ax[0].axhspan(ymin, ymax, color="yellow", alpha=0.08)
    for yy, v in calib:
        ax[0].plot([x1 + 5], [yy], "r<", ms=4)
        ax[0].text(x1 + 15, yy, f"{v:g}", color="red", fontsize=7, va="center")
    ax[0].set_title(f"interface @ {v_lower:.1f} mL  |  water {water_pct:.1f}%")
    ax[0].axis("off")

    ys = np.arange(ymin, ymax)
    ax[1].plot(prof, ys, label="I(y) row-median")
    ax[1].plot(smooth(prof), ys, "--", label="smoothed")
    ax[1].axhline(y_star, color="lime", label="interface")
    ax[1].invert_yaxis()
    ax[1].set_xlabel("intensity (0-1)")
    ax[1].set_ylabel("row (px)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
