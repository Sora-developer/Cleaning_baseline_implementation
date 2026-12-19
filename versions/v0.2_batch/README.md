# v0.2 — batch detector

Same detector as v0.1, but takes a `.zip`, folder or single image, reads per-image settings from a JSON config, guesses the ROI when none is given, and writes `results.csv`, `results.json` and an overlay PNG per image. Interactive mode was removed.

Reference output: [../../results/v0.2_batch/](../../results/v0.2_batch/). Usage: see the script docstring or `python interface_detector.py --help`.
