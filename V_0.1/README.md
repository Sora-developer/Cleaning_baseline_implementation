# Executive Summary & Central Idea

### The Engineering Problem
In petroleum inspection and laboratory multiphase fluid testing (e.g., centrifuge tubes, settling cylinders, API/ASTM BS&W tests), an emulsion or mixture settles into two immiscible liquid layers: typically **oil** (upper phase) and **water** (lower phase). Determining the exact liquid-liquid interface manually is prone to parallax error, lighting inconsistencies, and operator subjectivity.

### The Central Idea
The script solves this **without deep learning or training data**, relying on classical computer vision, robust statistics, and 1D signal processing:

1. **Dimensionality Reduction ($2D \to 1D$)**: In a vertical cylindrical container, fluid stratification is orthogonal to gravity. Across a narrow vertical column inside the tube, the fluid at any given depth $y$ is chemically and optically uniform. We can therefore collapse the 2D image region of interest (ROI) into a single 1D vertical intensity profile $I(y)$ using a **row-wise median**.
2. **Optimal Boundary Detection**: Because the two fluid phases exhibit distinct refractive indices, absorption, and scattering properties, the transition appears as a step edge. Finding the interface row $y^*$ is cast as an **optimal 2-phase piecewise-constant partition** (1D Otsu / minimum Sum of Squared Errors) or an **intensity gradient peak**.
3. **Sub-Pixel Estimation**: Fluid boundaries do not align with integer sensor pixels. A 3-point parabolic interpolation refines $y^*$ down to sub-pixel accuracy ($< 0.1\text{ px}$).
4. **Metrology & Calibration**: Known volumetric markings (graduations) on the tube are mapped via piecewise linear interpolation to convert the detected pixel height $y^*$ directly into milliliters ($\text{mL}$) and water cut percentage ($\%$).
5. **Uncertainty & Quality Estimation**: Meniscus curvature and emulsion thickness are quantified via the Full Width at Half Maximum (FWHM) of the transition gradient, and an SNR-like contrast metric flags ambiguous or poor-quality images.

---

# Step-by-Step Pipeline with Mathematical Formulations

```
  RGB Image
      │
      ▼
[1] Grayscale Conversion & 2D Gaussian Filtering:  Strip(x, y) * G_σ
      │
      ▼
[2] Row-wise Median Projection:  I(y) = Median_x( Strip(x, y) ) / 255.0
      │
      ▼
[3] Savitzky-Golay Smoothing:  p_smooth(y)
      │
      ▼
[4] Interface Row Detection y*:
      ├─ Method 1 (Default): 1D Step-Fitting (min SSE via prefix sums)
      └─ Method 2: Peak Absolute Gradient: max |dI / dy|
      │
      ▼
[5] Sub-Pixel Parabolic Refinement:  y* = j + δ*
      │
      ▼
[6] Transition Width (FWHM) & Contrast SNR Metrics
      │
      ▼
[7] Pixel-to-Volume Calibration:  V = Interp(y*, y_calib, V_calib)
      │
      ▼
Volumetric & Water % Output with Uncertainty Bounds
```

---

### Step 1: Preprocessing & 1D Profile Extraction (`row_profile`)

1. **Grayscale Conversion**:
   The input RGB image is converted into luminance values using standard ITU-R BT.601 perceptual weights:
   $$I_{\text{gray}}(x, y) = 0.299\,R(x, y) + 0.587\,G(x, y) + 0.114\,B(x, y)$$

2. **2D Region of Interest (ROI) & Gaussian Filter**:
   An ROI strip away from tube edges and graduation lines is extracted:
   $$\text{Strip}(x, y) = I_{\text{gray}}(x, y), \quad x \in [x_0, x_1), \ y \in [y_0, y_1)$$
   The strip is smoothed with a 2D isotropic Gaussian kernel of width $\sigma$ (default $\sigma = 1.5$):
   $$G_\sigma(x, y) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$$
   $$\widetilde{\text{Strip}}(x, y) = (\text{Strip} * G_\sigma)(x, y)$$

3. **Row-wise Median Projection**:
   For each vertical row $y$, the median across all horizontal pixels $x \in [x_0, x_1)$ is computed and normalized to $[0, 1]$:
   $$I_{\text{raw}}(y) = \operatorname{median}_{x \in [x_0, x_1)} \widetilde{\text{Strip}}(x, y)$$
   $$I(y) = \frac{I_{\text{raw}}(y)}{255.0}$$

---

### Step 2: Search Window & Curve Smoothing (`smooth`)

The vertical profile is restricted to the search region $y \in [y_{\min}, y_{\max}]$, producing a 1D discrete array $p[k]$ of length $N = y_{\max} - y_{\min}$.

To suppress residual high-frequency sensor noise while strictly preserving step edges and peak heights, the profile is smoothed using a **Savitzky-Golay filter** of window length $W = 2m + 1$ (default $W = 21$) and polynomial order $d = 3$:
$$p_{\text{smooth}}[k] = \sum_{j=-m}^m c_j \, p[k+j]$$
where coefficients $c_j$ represent the least-squares fitting of a local cubic polynomial over the window.

---

### Step 3: Interface Localization ($y^*$)

The user can select between two detection strategies:

#### Strategy A: Piecewise Constant Step-Fitting (`step_fit` — Default)
The profile is modeled as two constant intensity regions separated at index $k$:
$$\hat{p}[i] = \begin{cases} \mu_1(k), & 0 \le i < k \\ \mu_2(k), & k \le i < N \end{cases}$$
The optimal interface minimizes the Sum of Squared Errors (SSE):
$$\operatorname{SSE}(k) = \sum_{i=0}^{k-1} (p[i] - \mu_1(k))^2 + \sum_{i=k}^{N-1} (p[i] - \mu_2(k))^2$$
where $\mu_1(k)$ and $\mu_2(k)$ are the respective segment sample means:
$$\mu_1(k) = \frac{1}{k} \sum_{i=0}^{k-1} p[i], \quad \mu_2(k) = \frac{1}{N - k} \sum_{i=k}^{N-1} p[i]$$

**Vectorized $O(N)$ Implementation via Cumulative Sums**:
Using the identity $\sum (x - \mu)^2 = \sum x^2 - \frac{(\sum x)^2}{n}$, the calculation is accelerated:
$$C_1[k] = \sum_{i=0}^{k-1} p[i], \quad C_2[k] = \sum_{i=0}^{k-1} p[i]^2$$
For any partition $k$:
$$\begin{aligned}
s_1(k) &= C_1[k], & s_2(k) &= C_1[N] - C_1[k] \\
q_1(k) &= C_2[k], & q_2(k) &= C_2[N] - C_2[k] \\
n_1(k) &= k, & n_2(k) &= N - k
\end{aligned}$$
$$\operatorname{SSE}(k) = \left( q_1(k) - \frac{s_1(k)^2}{n_1(k)} \right) + \left( q_2(k) - \frac{s_2(k)^2}{n_2(k)} \right)$$
The discrete interface is located at:
$$j = \arg\min_{k \in [\text{margin}, N - \text{margin}]} \operatorname{SSE}(k)$$

#### Strategy B: Gradient Peak Detection (`gradient_peak`)
The 1D first spatial derivative is computed by central differences:
$$g[i] = \frac{p_{\text{smooth}}[i+1] - p_{\text{smooth}}[i-1]}{2}$$
The discrete boundary is chosen where the rate of change is highest:
$$j = \arg\max_{i} |g[i]|$$

---

### Step 4: Sub-Pixel Parabolic Refinement (`parabolic_refine`)

Discrete argmin/argmax restricts the interface to integer pixel rows. To resolve sub-pixel positions, a second-order Taylor expansion (parabola) is fitted to the 3 discrete points centered at index $j$:
$$(-1, a), \quad (0, b), \quad (1, c)$$
where:
- For step fitting: $a = \operatorname{SSE}[j-1], \ b = \operatorname{SSE}[j], \ c = \operatorname{SSE}[j+1]$
- For gradient peak: $a = |g[j-1]|, \ b = |g[j]|, \ c = |g[j+1]|$

Fitting $f(\delta) = c_2 \delta^2 + c_1 \delta + c_0$ across $\delta \in \{-1, 0, 1\}$:
$$c_0 = b$$
$$c_1 = \frac{c - a}{2}$$
$$c_2 = \frac{a - 2b + c}{2}$$

Setting $\frac{df}{d\delta} = 2 c_2 \delta + c_1 = 0$ yields the sub-pixel fractional offset $\delta^*$:
$$\delta^* = -\frac{c_1}{2 c_2} = \frac{a - c}{2(a - 2b + c)}$$
The exact global interface row coordinate in the image is:
$$y^* = y_{\min} + j + \delta^*$$

---

### Step 5: Transition Width & Contrast SNR Quality Metrics

1. **Full Width at Half Maximum (FWHM)** (`fwhm_of_peak`):
   The peak absolute gradient is $H = |g[j]|$. The algorithm searches symmetrically outward from $j$ to find the bounding indices where the gradient drops below half:
   $$l = \min \{i \le j \mid |g[i]| > H/2\}, \quad r = \max \{i \ge j \mid |g[i]| > H/2\}$$
   $$w_{\text{trans}} = r - l \quad (\text{pixels})$$
   $w_{\text{trans}}$ reflects meniscus thickness or the vertical extent of an emulsion/rag layer.

2. **Contrast SNR** (lines 173–174):
   Separability is evaluated using the difference of means relative to the pooled standard deviation of the two phases:
   $$\sigma_{\text{pooled}} = \sqrt{\frac{\operatorname{Var}(p_{0:j}) + \operatorname{Var}(p_{j:N})}{2}} + \epsilon$$
   $$\text{SNR}_{\text{contrast}} = \frac{|\mu_{\text{top}} - \mu_{\text{bot}}|}{\sigma_{\text{pooled}}}$$
   If $\text{SNR}_{\text{contrast}} < 3$ or $w_{\text{trans}} > 0.15 \times N$, a warning flags potential emulsion dispersion, bad illumination, or misaligned ROI.

---

### Step 6: Volumetric Calibration & Conversion (`px_to_ml`)

Given $M \ge 2$ calibration fiducial points $\{(y_m, V_m)\}_{m=1}^M$ sorted along the tube axis:

1. **Interpolation**:
   For $y^* \in [y_1, y_M]$, piecewise linear interpolation maps pixel row $y^*$ to volume $V$:
   $$V(y^*) = V_k + \frac{V_{k+1} - V_k}{y_{k+1} - y_k}(y^* - y_k), \quad y_k \le y^* \le y_{k+1}$$

2. **Extrapolation**:
   If $y^*$ falls outside calibrated bounds, the script applies linear extrapolation using the two outermost calibration points with an explicit warning.

3. **Phase Volume & Water Percentage** (lines 176–182):
   $$V_{\text{lower}} = \operatorname{clip}(V(y^*), 0, V_{\text{total}})$$
   $$V_{\text{upper}} = V_{\text{total}} - V_{\text{lower}}$$
   $$V_{\text{water}} = \begin{cases} V_{\text{lower}}, & \text{if lower phase is water} \\ V_{\text{upper}}, & \text{if lower phase is oil} \end{cases}$$
   $$\text{Water \%} = 100 \times \frac{V_{\text{water}}}{V_{\text{total}}}$$

4. **Uncertainty Propagation** (lines 184–187):
   The physical meniscus / transition width $w_{\text{trans}}$ gives an uncertainty boundary $\pm w_{\text{trans}}/2$:
   $$V_{\text{lo}} = V\left(y^* - \frac{w_{\text{trans}}}{2}\right), \quad V_{\text{hi}} = V\left(y^* + \frac{w_{\text{trans}}}{2}\right)$$
   $$\Delta V = \frac{|V_{\text{hi}} - V_{\text{lo}}|}{2}$$
   $$\text{Uncertainty}_{\text{water \%}} = 100 \times \frac{\Delta V}{V_{\text{total}}}$$
