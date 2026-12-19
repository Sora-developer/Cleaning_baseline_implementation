# 3. First-Principles Methodology (Bottom-Up Explanation)

To understand why the algorithm is structured this way, we derive every layer from fundamental physics, geometry, statistics, and metrology:

```
[Layer 5: Metrology & Physical Units]
  └─ Piecewise linear mapping converts optical coordinates (px) to volume (mL)
[Layer 4: Continuous Estimation (Sub-Pixel)]
  └─ Taylor series expansion overcomes camera sensor grid quantization
[Layer 3: Optimal Boundary Detection (Information & Estimation Theory)]
  └─ Maximum likelihood partitioning / 1D Otsu optimal cut
[Layer 2: Denoising & Edge Preservation]
  └─ Savitzky-Golay polynomial filtering preserves sharp step gradients
[Layer 1: Robust Dimensionality Reduction (Physics & Statistics)]
  └─ Planar gravity symmetry + Median projection (50% breakdown point)
```

---

### Layer 1: Physics & Robust Statistics (Why Median Profile?)
* **Physical Symmetry**: Gravity causes liquid stratification in planar horizontal sheets ($z$-axis alignment). Within the tube interior, properties are constant horizontally ($\frac{\partial \text{phase}}{\partial x} \approx 0$) and vary only vertically ($\frac{\partial \text{phase}}{\partial y} \neq 0$).
* **Outlier Vulnerability of Mean**: An arithmetic average $\frac{1}{W}\sum_{x} I(x, y)$ has a **breakdown point of 0%** — a single specular reflection, dust particle, or droplet stuck to the tube wall corrupts the entire row.
* **Median Robustness**: The median has a **50% breakdown point**. Up to half of the horizontal strip width can be covered in condensation drops or glass reflections without shifting the row intensity estimate.

---

### Layer 2: Signal Filtering (Why Savitzky-Golay?)
* Standard linear filters (moving average, standard low-pass Gaussian) attenuate high-frequency noise by blurring the signal. This broadens sharp step edges and degrades spatial localization.
* A **Savitzky-Golay filter** fits a localized polynomial of degree $d$ (here cubic, $d=3$) via orthogonal least squares. It acts as a shape-preserving low-pass filter that retains higher-order moments (edge sharpness, inflection locations, peak heights) without edge displacement.

---

### Layer 3: Boundary Detection (Why Step-Fitting is Equivalent to 1D Otsu)
Consider modeling the 1D profile $p[i]$ as two distinct phases corrupted by additive Gaussian white noise:
$$p[i] \sim \begin{cases} \mathcal{N}(\mu_1, \sigma^2), & 0 \le i < k \\ \mathcal{N}(\mu_2, \sigma^2), & k \le i < N \end{cases}$$
The negative log-likelihood of this two-state model is:
$$-\ln \mathcal{L}(k, \mu_1, \mu_2) \propto \sum_{i=0}^{k-1} (p[i] - \mu_1)^2 + \sum_{i=k}^{N-1} (p[i] - \mu_2)^2 = \operatorname{SSE}(k)$$
Minimizing $\operatorname{SSE}(k)$ is the **Maximum Likelihood Estimator (MLE)** for the transition position $k$. 

Furthermore, total sum of squares $\text{SST} = \sum (p[i] - \bar{p})^2$ is constant. Decomposing variance:
$$\text{SST} = \operatorname{SSE}(k) + \text{SSB}(k)$$
where $\text{SSB}(k) = n_1(\mu_1 - \bar{p})^2 + n_2(\mu_2 - \bar{p})^2$ is the **between-class variance**. Thus:
$$\min_k \operatorname{SSE}(k) \iff \max_k \text{SSB}(k)$$
This proves that the step-fitting method in `versions/v0.1_baseline/interface_detector.py` is mathematically identical to **Otsu’s discriminant criterion applied to spatial 1D partitioning**, guaranteeing an optimal global threshold between the two phases.

---

### Layer 4: Discrete-to-Continuous Bridge (Why Parabolic Refinement?)
* Digital camera sensors sample physical light into discrete grid units (pixels). An interface falling at pixel $y = 523.4$ would be quantized by a discrete argmin to $y = 523$, introducing a continuous error up to $\pm 0.5\text{ px}$.
* Because the underlying physical objective function (SSE or blurred gradient magnitude) is smooth and continuous, any local extremum can be approximated around its discrete minimum $j$ by its 2nd-order Taylor series:
  $$f(j + \delta) \approx f(j) + f'(j)\delta + \frac{1}{2}f''(j)\delta^2$$
* Solving $\frac{d}{d\delta}f(j + \delta) = 0$ yields the vertex of the parabola passing through $(-1, a), (0, b), (1, c)$, recovering sub-pixel boundary locations with standard errors typically under $0.05\text{ px}$.

---

### Layer 5: Metrology & Physical Unit Calibration
* Real laboratory tubes are rarely perfect mathematical cylinders across their entire height — centrifuge tubes frequently have conical tips at the base, and perspective distortion (camera perspective foreshortening) causes pixel pitch $\frac{\Delta y}{\Delta V}$ to vary along the tube.
* Rather than assuming a single global constant scale factor ($\text{px}/\text{mL}$), the system uses **piecewise linear interpolation** over a list of calibrated graduation marks:
  $$y \mapsto V(y)$$
* This local linear calibration automatically compensates for vertical perspective slant and local variations in tube geometry