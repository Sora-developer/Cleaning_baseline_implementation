"""
Batch oil/water interface detector (classical, no deep learning).

Pipeline per image: ROI strip -> grayscale -> blur -> row-median profile I(y)
  -> interface row y* (step-fit or gradient) -> pixel->mL (graduation
  calibration) -> water %.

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
  "default": {"total_ml": 100, "lower_phase": "water", "method": "step"},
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

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import savgol_filter

import matplotlib
matplotlib.use("Agg")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULTS = dict(total_ml=100.0, lower_phase="water", method="step", blur=1.5)


# ---------------------------------------------------------------- helpers
def parabolic_refine(arr, i):
    if i <= 0 or i >= len(arr) - 1:
        return float(i)
    a, b, c = arr[i - 1], arr[i], arr[i + 1]
    denom = a - 2 * b + c
    if abs(denom) < 1e-12:
        return float(i)
    return i + 0.5 * (a - c) / denom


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
    if y < ys[0] or y > ys[-1]:
        i = (0, 1) if y < ys[0] else (-2, -1)
        slope = (ml[i[1]] - ml[i[0]]) / (ys[i[1]] - ys[i[0]])
        return float(ml[i[0]] + slope * (y - ys[i[0]])), True
    return float(np.interp(y, ys, ml)), False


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
    roi = cfg.get("roi") or auto_roi(gray)
    roi_auto = not cfg.get("roi")
    x0, _, x1, _ = roi
    h = gray.shape[0]
    calib = [tuple(map(float, c)) for c in cfg["calib"]] if cfg.get("calib") else None
    if cfg.get("search"):
        ymin, ymax = cfg["search"]
    elif calib:
        ymin, ymax = int(min(c[0] for c in calib)), int(max(c[0] for c in calib))
    else:
        ymin, ymax = int(roi[1]), int(roi[3])
    ymin, ymax = int(max(0, ymin)), int(min(h, ymax))
    if ymax - ymin < 20:
        raise ValueError("search window too small")

    prof = row_profile(gray, x0, x1, cfg["blur"])[ymin:ymax]
    if cfg["method"] == "step":
        k, _, mu_t, mu_b = step_fit(smooth(prof))
        j = int(np.clip(round(k), 1, len(prof) - 1))
        g = np.gradient(smooth(prof))
        width = fwhm_of_peak(np.abs(g), int(np.argmax(np.abs(g))))
    else:
        k, g = gradient_peak(prof)
        j = int(np.clip(round(k), 1, len(prof) - 1))
        mu_t, mu_b = prof[:j].mean(), prof[j:].mean()
        width = fwhm_of_peak(np.abs(g), j)
    y_star = ymin + k

    sd = np.sqrt(0.5 * (prof[:j].var() + prof[j:].var())) + 1e-9
    contrast = abs(mu_t - mu_b) / sd

    total = float(cfg["total_ml"])
    notes = []
    if calib:
        v_lower, extrap = px_to_ml(y_star, calib)
        if extrap:
            notes.append("extrapolated outside calibration")
        ml_lo = px_to_ml(y_star - width / 2, calib)[0]
        ml_hi = px_to_ml(y_star + width / 2, calib)[0]
        unc_ml = abs(ml_hi - ml_lo) / 2
    else:
        # no graduations: linear-in-pixels over the search window.
        # APPROXIMATE only -- the tube is conical, so volume is non-linear in y.
        v_lower = total * (ymax - y_star) / (ymax - ymin)
        unc_ml = total * (width / 2) / (ymax - ymin)
        notes.append("no calibration: linear-in-pixels estimate")
    v_lower = float(np.clip(v_lower, 0, total))
    v_upper = total - v_lower
    v_water = v_lower if cfg["lower_phase"] == "water" else v_upper

    if contrast < 3 or width > 0.15 * len(prof):
        notes.append("low contrast / broad transition (emulsion? bad ROI?)")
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
        method=cfg["method"],
        roi=list(map(int, roi)),
        search=[ymin, ymax],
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
    ap.add_argument("--method", choices=["step", "gradient"])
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
                                 lower_phase=args.lower_phase).items()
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
                      f"+/-{res['water_pct_uncertainty']}  snr={res['contrast_snr']}"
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
