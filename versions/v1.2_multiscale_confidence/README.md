# Oil/Water Interface Detector — V2 (repo version v1.2)

Classical (no deep learning) estimator of the oil/water interface row in test-tube
photos, converted to water %. V2 extends the batch version (`versions/v0.2_batch/interface_detector.py`,
here called **V1-batch**) with preprocessing, multi-scale edge detection, confidence
scoring, polynomial calibration and an adaptive search window.

> **Naming:** "V2" in this document is repo version v1.2; "V1-batch" is v0.2 (`../v0.2_batch/`).
>
> **Status in one line:** the V2 machinery works and is tested, but on the 7 sample
> images it is **not demonstrably better than V1-batch** — there is no ground truth
> to score against, and CLAHE helped one image and hurt another. See sections 2–3.

---

## 1. What V2 adds, and the full architecture

### 1.1 Pipeline

```
 input (.zip | folder | image)
        │  safe unzip (skips __MACOSX, zip-slip guard) → image list
        ▼
 load_image            RGB, EXIF-rotation applied → gray (float32, 0..255)
        ▼
 ROI                   config "roi"  OR  auto_roi(gray)     (raw gray)
        ▼
 ┌─ NEW  preprocess(gray) ────────────────────────────────┐
 │   enhance_contrast   CLAHE (clip 2.0, 8×8 tiles)       │  --no-clahe
 │   remove_reflections 3×3 elliptical morphological open │  --no-despeckle
 └────────────────────────────────────────────────────────┘
        ▼
 row_profile           Gaussian blur → row-wise median over ROI columns → I(y)
        ▼
 search window         explicit "search"  >  calib range  >  ROI rows
        │               NEW: auto_search_window narrows it   --no-auto-search
        ▼
 interface detection   method = step | gradient | NEW multiscale
        │                 step       two-constant SSE fit (1-D Otsu) + sub-pixel
        │                 gradient   argmax |dI/dy| of Savitzky-Golay profile
        │                 multiscale argmax of fused |dI/dy| at σ = 1,2,4,8
        ▼
 NEW compute_confidence   0..1 score (step: phase separation; gradient: peak/noise)
        ▼
 pixel → mL            NEW make_px_to_ml: polynomial fit (≥3 pts) or interpolation
        │               no calibration → linear-in-pixels over full tube (approximate)
        ▼
 water % (+ uncertainty from transition width)
        ▼
 outputs               results.csv, results.json, one overlay PNG per image
```

### 1.2 New components

| # | Component | What it does | Control |
|---|-----------|--------------|---------|
| 1 | `enhance_contrast` | CLAHE local contrast enhancement on the 8-bit gray image | `--no-clahe`, config `clahe` |
| 1 | `remove_reflections` | 3×3 morphological opening to suppress small bright specular spots | `--no-despeckle`, config `despeckle` |
| 2 | `multi_scale_interface` + `multiscale_peak` | \|gradient\| of the profile at σ ∈ {1,2,4,8}, fused with weights 1/σ; interface = peak of the fused response (5 samples at each end ignored) | `--method multiscale` |
| 3 | `compute_confidence` | Step: `separation / pooled_std / 5`. Gradient/multiscale: `peak / median-noise / 10`. Clipped to [0,1]. Written to the `confidence` CSV column; below 0.3 adds a "low confidence" note | automatic |
| 4 | `fit_calibration_curve`, `make_px_to_ml` | Polynomial pixel→mL fit when ≥3 calibration points (degree = min(`calib_degree`, n−1), default 2); linear interpolation for 2 points. Outside the calibrated rows it continues **linearly from the end slope** (a polynomial would diverge). Warns if the fitted curve is non-monotonic | `--calib-degree`, config `calib_degree` |
| 5 | `auto_search_window` | Window = first..last row whose \|gradient\| is in the top quartile, padded 10 % each side. Only used when no explicit `search` is given | `--no-auto-search`, config `auto_search` |

Design decisions worth knowing:
- The ROI guess (`auto_roi`) runs on the **raw** gray image; CLAHE/despeckle apply only to the profile.
- With **no calibration**, the pixel→volume scale uses the full tube extent (calib range / ROI rows), *not* the adaptive window; otherwise the reported water % would change with the window.
- One bad image never stops the batch; failures are listed at the end.
- Interactive mode was removed in V1-batch; all settings come from a hand-written JSON config or the automatic guesses.

### 1.3 Usage

```
python interface_detector.py ../../data/sample_images --outdir results
python interface_detector.py ../../data/sample_images --config cfg.json --outdir results
python interface_detector.py ../../data/sample_images --method multiscale --no-clahe
```

Config (`cfg.json`), keyed by image basename or `"default"`:
```json
{
  "default": {"total_ml": 100, "lower_phase": "water", "method": "step",
              "calib_degree": 2, "clahe": true, "despeckle": true, "auto_search": true},
  "salmari_torch_01.jpg": {"roi": [770, 380, 880, 1700],
                           "calib": [[372, 100], [487, 90], [590, 80]],
                           "search": [380, 1650]}
}
```
Precedence: CLI flag > per-image entry > `"default"` entry > built-in defaults.

---

## 2. How the additions affected the results

**Test set:** the 7 images in `data/sample_images/` (backlit ×2, no-light ×3, torch ×2).
**No ground truth and no graduation calibration were used**, so every water % below is
the approximate linear-in-pixels value, and "better/worse" is judged by whether the
green interface line in the overlay PNG sits on a visible phase boundary.

### 2.1 Water % by configuration

| Image | V1-batch (= V2 all features off) | **V2 default** (CLAHE + despeckle + auto-window) | V2, no CLAHE | V2, `gradient` | V2, `multiscale` |
|---|---|---|---|---|---|
| backlit_01 | 32.98 | 32.97 | 33.00 | 87.38 | 64.86 |
| backlit_02 | 52.69 | 52.75 | 52.64 | 0.07 | 82.60 |
| nolight_01 | 56.72 | 56.76 | **95.53** | 69.01 | 71.65 |
| nolight_02 | 43.29 | **31.46** | 43.22 | 94.43 | 94.46 |
| nolight_03 | 48.29 | 48.41 | 48.37 | 49.22 | 58.55 |
| torch_01 | 53.55 | 53.50 | 53.54 | 53.57 | 60.83 |
| torch_02 | 55.62 | 55.61 | 55.62 | 55.48 | 55.42 |

V2 default confidence: 0.27, 0.43, 0.16, 0.50, 0.47, 0.14, 0.60 (same image order).
(Gradient/multiscale columns use V2's default preprocessing.)

### 2.2 Feature by feature

- **Preprocessing (CLAHE) — the only feature that changes results, in both directions.**
  - `nolight_01`: helps. Without CLAHE the line jumps to the top of the image (95.5 %); with it, it sits at the bottom of the graduated sleeve (56.8 %).
  - `nolight_02`: hurts. CLAHE moves the line from 43.2 % to 31.5 %, down into the tapered tip. Neither value sits on the dark-oil/amber boundary, but the CLAHE one is further off.
  - It also *lowers* the confidence and contrast scores on most images, because it amplifies noise inside each phase as well as the edge. So the confidence metric partly measures the preprocessing, not just the image.
  - Other five images: changes ≤ 0.1 percentage points.
- **Reflection removal:** < 0.1 pp change on every image; no visible benefit on this set (the specular patches on the phone/torch images are larger than a 3×3 kernel).
- **Adaptive search window:** with CLAHE on it returned essentially the full range, so no effect. With CLAHE **off** it *caused* the `nolight_01` failure (95.5 %); with a fixed window and no CLAHE the result is 56.7 %. It is not a safe default on its own.
- **Multi-scale and gradient methods:** unstable. They lock onto the strongest single edge (sleeve top, graduation marks, phone bezel), giving values like 0.07 % and 94 %. They agree with `step` only on `torch_02` and (gradient) `nolight_03`/`torch_01`.
- **Confidence score:** works as a flag, not yet a validated metric. Low scores did coincide with images where the line looked questionable (`nolight_01`, `torch_01`), but I have not checked it against errors, and CLAHE shifts its scale.
- **Polynomial calibration:** verified on synthetic quadratic points (exact inside the range, within 0.5 % when extrapolating 100 px beyond it; two-point case falls back to linear). **Not tested on real images** — none of your samples have usable graduation clicks yet.

### 2.3 Is V2 better than V1-batch?

**Not on the evidence available.**
- On 5 of 7 images V2 default and V1-batch agree to within 0.15 pp.
- On `nolight_01` they agree (56.7 %), but only because CLAHE offsets the adaptive-window failure; V1-batch gets there without either.
- On `nolight_02` V2 default is *worse* (31.5 % vs 43.3 %, judged on the overlay).
- The new capabilities that are unambiguously useful are the confidence column and the polynomial calibration, which matter once real calibration data exists. The preprocessing and the adaptive window are not yet shown to help.
- Neither version is proven correct: with no ground truth, agreement between V1 and V2 means they make the same choice, not that the choice is right.

**Practical recommendation:** for now run V2 with `--no-auto-search`, and treat CLAHE as a per-image-type setting (it helped a bright no-light image, hurt a dark one) rather than a global default, until it can be tuned against ground truth.

---

## 3. Limitations

**Detection**
1. **Single global step.** The `step` method picks one two-constant split over the whole window. These tubes contain several intensity steps (dark sleeve, graduated region, liquid, tapered tip), so it can pick the wrong one, as it does on `nolight_02` and, with some settings, `nolight_01`/`backlit_01`.
2. **Dark oil vs sleeve.** The black graduated sleeve sits next to the dark oil layer and the two are hard to separate by intensity alone. The detector has no notion of "which edge is the oil/water boundary".
3. **Edge-based methods** (`gradient`, `multiscale`) always take the strongest edge, which is often not the interface. They are unreliable on this data.
4. **Emulsion layer.** The third oil type has a diffuse emulsion zone; a single sharp interface row is the wrong model, and transition width / low-confidence flags are the only signal.
5. **Lighting.** Backlighting (phone screen, torch) creates bright halos and gradients across the tube that dominate the profile; CLAHE and a 3×3 opening do not remove them.

**Measurement**
6. **No real volume yet.** Without graduation points the output is linear in pixels, but the tubes are **conical**, so that is only approximate and biased low in the tapered section. Calibration needs ≥ 3 clicked/known graduations per image (or tube geometry, not implemented).
7. **Polynomial fit risks.** With exactly 3 points a quadratic interpolates them exactly, so a single mis-clicked graduation distorts the curve; the monotonic check catches only gross cases. Extrapolation is linear and flagged, but still unreliable far outside the range.
8. **Uncertainty** is derived from the transition width only. It ignores calibration error, ROI placement, tube tilt and parallax, so it understates the true error.
9. **Confidence is heuristic** (fixed divisors 5 and 10), not calibrated to actual error, and not comparable across CLAHE on/off.

**Automation**
10. **Auto ROI is a heuristic** (darkest column band in the upper part of the image). It hit the tube on all 7 samples but may fail on a lighter oil, a dark background, or a tilted tube. Check the overlay PNGs.
11. **Fixed row ranges** (5 %–80 % of image height) assume a roughly centred, upright tube.
12. **Auto search window** can hide the true interface (see 2.2). Its 75th-percentile rule is a placeholder, not tuned.

**Validation**
13. **No ground truth was used.** All "better/worse" judgements are visual. The target of > 95 % accuracy cannot be claimed or refuted from these runs. Needed next: lab water % for each image, then a per-image error table and, ideally, per-lighting-type presets.
14. **Tiny sample** (7 images, one tube set). Nothing here generalises to the 30+ images or the three oil types without testing.

**Suggested next steps:** (a) add the lab ground-truth values and score each configuration; (b) restrict the search to the region below the sleeve, or score candidate edges by phase colour instead of taking the strongest; (c) add conical-tube volume calibration from known geometry; (d) per-lighting-type presets (backlit / torch / no-light).
