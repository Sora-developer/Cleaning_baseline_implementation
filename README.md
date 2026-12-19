# Oil/Water Interface Detection — Baseline Implementations

Classical computer-vision baselines (no deep learning) for estimating the **water percentage in a crude-oil sample** from a photo of the test tube. The detector finds the oil/water interface row in the image and converts it to a water volume %, replacing the manual check of water-layer vs oil-layer level.

This repo holds the successive versions of the baseline, the sample images they were run on, reference outputs, and the method write-ups.

> **Status:** the pipeline runs end to end, but there is no ground truth in this repo yet, so accuracy against the lab values has not been measured. See [Known limitations](versions/v1.2_multiscale_confidence/README.md#3-limitations).

## Repository layout

```
.
├── versions/                         one folder per iteration, each a standalone script
│   ├── v0.1_baseline/                single image, interactive or CLI, step-fit / gradient
│   ├── v0.2_batch/                   zip / folder / image input, JSON config, CSV + overlays
│   ├── v1.1_preprocessing/           v0.1 + CLAHE, reflection removal, multi-scale, confidence
│   └── v1.2_multiscale_confidence/   v0.2 + the same additions, polynomial calibration, auto window
├── data/
│   ├── sample_images/                7 test-tube photos (backlit, no-light, torch)
│   └── legacy_samples/               2 images used by the single-image v0.1 / v1.1
├── results/                          reference outputs per version (CSVs, overlays)
├── requirements.txt
└── README.md
```

## Versions at a glance

| Version | Input | Interface methods | Extras | Details |
|---|---|---|---|---|
| **v0.1** | one image | `step`, `gradient` | interactive ROI / graduation clicking, piecewise-linear mL calibration | [script](versions/v0.1_baseline/interface_detector.py) |
| **v0.2** | `.zip`, folder or image | `step`, `gradient` | batch run, per-image JSON config, auto ROI, `results.csv` / `.json` + overlay PNGs | [script](versions/v0.2_batch/interface_detector.py) |
| **v1.1** | one image | `step`, `gradient` | CLAHE, reflection removal, multi-scale gradient helpers, confidence score, polynomial calibration | [script](versions/v1.1_preprocessing/interface_detector.py) |
| **v1.2** | `.zip`, folder or image | `step`, `gradient`, `multiscale` | everything in v0.2 and v1.1, plus an adaptive search window | [README](versions/v1.2_multiscale_confidence/README.md) |

The v1.2 README also compares v1.2 against v0.2 on the 7 sample images. On that evidence v1.2 is not demonstrably better than v0.2.

## Pipeline

```
image → ROI strip → grayscale → blur → row-median profile I(y)
      → interface row y* (step-fit | gradient | multiscale) → sub-pixel refine
      → pixel → mL (graduation calibration) → water %
```

Full derivation: [docs/methodology.md](docs/methodology.md) and [docs/first_principles.md](docs/first_principles.md).

## Quick start

```bash
pip install -r requirements.txt

# batch run on the sample photos (v1.2)
cd versions/v1.2_multiscale_confidence
python interface_detector.py ../../data/sample_images --outdir out

# single image with explicit ROI and calibration (v0.1)
cd ../v0.1_baseline
python interface_detector.py ../../data/legacy_samples/sample_image1.jpg \
    --roi 770 380 880 1700 \
    --calib "372:100,487:90,590:80,715:70,830:60,950:50" \
    --search 380 1650 --total-ml 100 --lower-phase water
```

Each script prints its full usage with `--help`. Outputs from batch runs go to `--outdir`: `results.csv`, `results.json` and one overlay PNG per image.

## Reference results

Stored under [`results/`](results/). They were produced without graduation calibration, so water % values are linear-in-pixels approximations.
