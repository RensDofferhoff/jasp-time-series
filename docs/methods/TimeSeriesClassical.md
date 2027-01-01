# Methods Card: Classical Time Series (`jaspTimeSeriesNeo`)

> **Tier 2 Analysis Specification** — Maps QML options, strict time/date preprocessing, descriptive time-series summaries, unit-root and stationarity tests, transformations, Gaussian state-space SARIMAX estimation and forecasting, periodogram/Daniell spectral estimation, `@jasp.step` caching, tables, and Vega-Lite v6 plots across all classical analyses in `jasp-time-series` (`src/jasp_time_series/`).

- **Module ID:** `jaspTimeSeriesNeo` (`jasp_time_series`)
- **Analysis ID(s):** `DescriptivesTimeSeries`, `StationarityTimeSeries`, `ARIMATimeSeries`, `SpectralTimeSeries`
- **Python Source Files:** `src/jasp_time_series/__init__.py`, `_common.py`, `descriptives.py`, `stationarity.py`, `arima.py`, `spectral.py`
- **Core `jasp-stats` & Engine Functions:** `jasp_stats.moments` (`safe_mean`, `safe_std`, `safe_var`), `jasp_stats.correlations` (`safe_corrcoef_pair`), `jasp_stats.timeseries` (`complete_series`, `compute_sample_acf`, `compute_sample_pacf`, `compute_acf_bartlett_bounds`, `fit_smoother_1d`, `loess_1d`) — see [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 02: Nonparametric, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md), and [Chapter 03: Linear Models, GLM, LMM & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md) — plus pure-Rust `jaspbayes_rs.bsts_kalman_filter` for missing-value SARIMAX filtering and multi-step forecasting.
- **Reference R Implementation:** `jaspTimeSeries` + `stats` (`acf`, `pacf`, `arima`, `Box.test`, `spec.pgram`, `kernel`, `spec.taper`, `nextn`) + `tseries 0.10.59` (`adf.test`, `pp.test`, `kpss.test`) + `forecast 9.0.0` (`Arima`, `auto.arima`, `BoxCox`, `BoxCox.lambda`, `findfrequency`, `ndiffs`, `nsdiffs`, `forecast`).

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Descriptives, Lag Smoothers, ACF, PACF & Bartlett Bands (`DescriptivesTimeSeries`)

Given a time-ordered series $y_1, \dots, y_T$ with $n_{\mathrm{valid}}$ non-missing observations (`compute_ts_descriptives_step`):

- **Summary statistics:** Sample mean (`safe_mean`), unbiased sample standard deviation and variance (`ddof = 1` via `safe_std`, `safe_var`), range $\max y - \min y$, first and last non-missing values (`Start`, `End`), and lag 1 autocorrelation computed as the Pearson correlation `safe_corrcoef_pair` over all finite adjacent pairs $(y_t, y_{t-1})$ ($t = 2, \dots, T$; requires $T \ge 3$, $\ge 2$ finite pairs, and positive range in both series).
- **Lag Plot (`build_lag_plot_step`):** Plots $(y_{t-L}, y_t)$ for $t = L + 1, \dots, T$ with optional 1D regression smoother (`jasp_stats.timeseries.fit_smoother_1d`): either Cleveland degree 2 tricube LOESS (`span = 0.75`, falling back to OLS when $n < 4$ or $< 3$ unique $x$ values) or OLS linear regression, with pointwise Student $t$ confidence ribbons at level `lagPlotRegressionCiLevel`.
- **Sample ACF, PACF & Confidence Bounds (`jasp_stats.timeseries`, `build_acf_pacf_step`):** After applying `complete_series` (`"listwise"` or `"longest"`), let $n$ be the retained length and $d_t = y_t - \bar{y}$ (internally scaled by $\max_t |d_t|$ for numerical stability):
  ```math
  r_k = \frac{\sum_{t=1}^{n - k} d_t d_{t + k}}{\sum_{t=1}^{n} d_t^2} \quad (k = 0, \dots, L,\; r_0 = 1),
  \qquad
  \phi_{k, k} = \frac{r_k - \sum_{j=1}^{k-1} \phi_{k-1, j}\, r_{k - j}}{1 - \sum_{j=1}^{k-1} \phi_{k-1, j}\, r_j} \quad (k = 1, \dots, L),
  \tag{1}
  ```
  with Durbin–Levinson update $\phi_{k, j} = \phi_{k-1, j} - \phi_{k, k} \phi_{k-1, k - j}$ for PACF. With $z = \Phi^{-1}\bigl((1 + c)/2\bigr)$, symmetric confidence half-widths at lag $k \ge 1$ are:
  ```math
  h_k^{\mathrm{WN}} = \frac{z}{\sqrt{n}} \quad (\text{white noise / PACF}),
  \qquad
  h_k^{\mathrm{MA}} = z \sqrt{\frac{1 + 2 \sum_{j=1}^{k-1} r_j^2}{n}} \quad (\text{Bartlett MA}(k - 1)\text{, ACF only}).
  \tag{2}
  ```

---

### 1.2 Transformations & Stationarity Tests (`StationarityTimeSeries`)

#### Sequential Transformation Pipeline (`transform_series_step`)

Enabled transformations are applied strictly in the following order:

1. **Log (`log`):** $\log_{10}(y_t)$ or $\ln(y_t)$ (requires all finite values strictly positive).
2. **Root (`root`):** $\sqrt{y_t}$ or $y_t^{1/3}$ (requires all finite values non-negative).
3. **Box–Cox (`box_cox`, `apply_boxcox`):**
   ```math
   y_t^{(\lambda)} =
   \begin{cases}
   \ln(y_t), & \lambda = 0, \\[4pt]
   \dfrac{\mathrm{sgn}(y_t)\,|y_t|^{\lambda} - 1}{\lambda}, & \lambda \ne 0,
   \end{cases}
   \tag{3}
   ```
   where `boxCoxLambdaSpecification = "auto"` selects $\hat{\lambda} \in [-0.9, 2.0]$ (`lower = max(lower, 0)` when any finite $y_t \le 0$) minimizing Guerrero's coefficient of variation of block SD-to-mean ratios $s_b / \bar{y}_b^{1 - \lambda}$ across non-overlapping blocks of length `max(2, round(freq))` (`boxcox_lambda_guerrero`, bounded Brent optimization, `xatol = 1e-8`).
4. **Polynomial Detrending (`detrend`, `_fit_poly_detrend`):** Fits OLS polynomial $\sum_{j=0}^{d} \beta_j \tilde{t}^j$ on rescaled time index $\tilde{t} \in [-1, 1]$ and replaces $y_t$ with residuals. In `"auto"` mode, fits degrees $0, 1, \dots, d_{\max}$ and selects the minimizer of $\mathrm{AIC} = -2\ell + 2(d + 2)$ or $\mathrm{BIC} = -2\ell + (d + 2)\ln n$ using Gaussian log-likelihood $\ell = -\frac{n}{2}(\ln(2\pi) + 1 + \ln(\mathrm{RSS}/n))$.
5. **Differencing (`difference`):** Applies $D$ repeated lag $L$ differences $\Delta_L^D y_t$, left-padding the first $L \cdot D$ entries with `NaN` to preserve observation alignment.

#### Unit-Root & Stationarity Tests (`adf_test`, `pp_test`, `kpss_test`)

Let $s_{\ell}^2(u) = \frac{1}{n}\sum_{t=1}^{n} u_t^2 + \frac{2}{n}\sum_{i=1}^{\ell}\bigl(1 - \frac{i}{\ell + 1}\bigr)\sum_{t=i+1}^{n} u_t u_{t-i}$ denote the Newey–West Bartlett long-run variance estimator (`_newey_west_long_run_var`) with short lag truncation $\ell = \lfloor 4(n / 100)^{1/4} \rfloor$:

1. **Augmented Dickey–Fuller (`adf_test`, $H_0$: non-stationary):** Fits OLS with intercept, linear trend, and default lag $k = \lfloor (n - 1)^{1/3} \rfloor$:
   ```math
   \Delta y_t = \mu + \gamma y_{t-1} + \beta t + \sum_{j=1}^{k} \delta_j \Delta y_{t-j} + \varepsilon_t,
   \qquad
   t_{\mathrm{ADF}} = \frac{\hat{\gamma}}{\mathrm{SE}(\hat{\gamma})}.
   \tag{4}
   ```
2. **Phillips–Perron (`pp_test`, $H_0$: non-stationary):** Fits $y_t = \mu + \beta(t - n/2) + \alpha y_{t-1} + u_t$ ($n = T - 1$), forms $s_u^2 = n^{-1}\sum u_t^2$, $s_{\ell}^2 = s_{\ell}^2(u)$, and trend-adjusted denominator $D_x = \frac{n^2(n^2 - 1)}{12}\sum y_{t-1}^2 - n\bigl(\sum t y_{t-1}\bigr)^2 + n(n+1)\bigl(\sum t y_{t-1}\bigr)\bigl(\sum y_{t-1}\bigr) - \frac{n(n+1)(2n+1)}{6}\bigl(\sum y_{t-1}\bigr)^2$:
   ```math
   Z(\alpha) = n(\hat{\alpha} - 1) - \frac{n^6}{24 D_x}(s_{\ell}^2 - s_u^2),
   \qquad
   Z(t_{\alpha}) = \sqrt{\frac{s_u^2}{s_{\ell}^2}}\, t_{\alpha} - \frac{n^3}{4\sqrt{3 D_x s_{\ell}^2}}(s_{\ell}^2 - s_u^2).
   \tag{5}
   ```
3. **KPSS (`kpss_test`, $H_0$: level or trend stationary):** Computes OLS residuals $e_t$ from a constant (`Level`) or constant plus linear time trend (`Trend`), partial sums $S_t = \sum_{j=1}^{t} e_j$, and test statistic:
   ```math
   \eta = \frac{\frac{1}{n^2}\sum_{t=1}^{n} S_t^2}{s_{\ell}^2(e)}.
   \tag{6}
   ```

All $p$ values are linearly interpolated (clamped at table bounds, matching R `approx(..., rule = 2)`) from the Banerjee et al. (1993) / Fuller tables (`_ADF_CRIT_TABLE` for ADF and $Z(t_\alpha)$, `_PP_ALPHA_CRIT_TABLE` for $Z(\alpha)$) and Kwiatkowski et al. (1992) tables (`_KPSS_LEVEL_CRIT`, `_KPSS_TREND_CRIT`). Out-of-range statistics trigger `<` or `>` cell footnotes on the $p$ column.

---

### 1.3 Classical SARIMAX Estimation, Auto-Selection, Diagnostics & Forecasting (`ARIMATimeSeries`)

#### Model & Reparameterization (`fit_sarimax`)

Using the R `stats::arima` sign convention, $\mathrm{SARIMAX}(p, d, q)(P, D, Q)_m$ models $y_t - X_t \beta$ with expanded polynomials $\phi(B) = (1 - \sum_{i=1}^{p} \phi_i B^i)(1 - \sum_{j=1}^{P} \Phi_j B^{jm})$ and $\theta(B) = (1 + \sum_{i=1}^{q} \theta_i B^i)(1 + \sum_{j=1}^{Q} \Theta_j B^{jm})$ (`_expand_arma_polys`):

```math
\phi(B)\,\Delta^d \Delta_m^D (y_t - X_t \beta) = \theta(B)\,\varepsilon_t,
\qquad
\varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2).
\tag{7}
```

When `intercept = True`, $X_t$ automatically includes an intercept column (`1`) if $d + D = 0$, a linear drift column ($t = 1, \dots, n_{\mathrm{work}}$) if $d + D = 1$, and neither if $d + D \ge 2$, followed by any assigned `covariates`. Stationarity of AR/SAR and invertibility of MA/SMA are strictly enforced during BFGS optimization via the Jones (1980) / Monahan (1984) unconstrained $\to$ `cap * tanh(u)` (`cap = 0.9999` AR, `0.99999` MA) $\to$ Levinson–Durbin bijection (`_pacf_to_ar`).

#### Exact State-Space Kalman Likelihood, Steady-State IIR Filter & Profiled GLS (`_eval_loglik_and_beta`)

The ARMA dynamics are cast in Gardner–Harvey–Phillips (GHP) companion state-space form of dimension $r = \max(1, p + Pm, q + Qm + 1)$ with transition matrix $T$ (first column $\phi_{\mathrm{pad}}$, superdiagonal $1$) and stationary initial covariance $P_0$ solving the discrete Lyapunov equation $P_0 = T P_0 T^\top + R R^\top$ (`_build_stationary_ghp`, solved in closed form for $r \le 2$, via $(I - T \otimes T) \mathrm{vec}(P_0) = \mathrm{vec}(R R^\top)$ for $3 \le r \le 10$, and via Bartels–Stewart Schur decomposition for $r > 10$):

- **Complete series:** `_ghp_companion_filter_series` simultaneously filters the differenced series $w = \Delta^d \Delta_m^D y$ and every differenced regressor column in $O(n r^2)$ using pre-allocated in-place Riccati work buffers (with a dedicated 1D fast path when filtering a single series). Once the Riccati covariance converges to steady state ($t \ge r + 4$, $|F_t - 1| < 10^{-11}$, and $\max |P_{t+1} - P_t| < 10^{-11}$), $F_t$ and the Kalman gain $K$ are constant, and the companion state recursion $v_t = y_t - a_{t, 0}$, $a_{t+1} = T a_t + K v_t$ is algebraically identical to a Direct Form II Transposed constant-coefficient IIR filter in $z_t = -a_t$:
  ```math
  v_t = y_t + z_{t, 0},
  \qquad
  z_{t+1, i} = -\phi_i y_t + z_{t, i+1} - (K_i - \phi_i) v_t
  \quad (i = 0, \dots, r - 1,\; z_{t, r} \equiv 0),
  \tag{8a}
  ```
  evaluated across the entire remaining tail in a single C call to `scipy.signal.lfilter` with $b = [1, -\phi_0, \dots, -\phi_{r-1}]$, $a = [1, K_0 - \phi_0, \dots, K_{r-1} - \phi_{r-1}]$, and initial state $z_i = -a_t$. Regression coefficients $\hat{\beta}$ are profiled via exact GLS on standardized innovations $v_t / \sqrt{F_t}$ (closed-form scalar dot product when $k_{\mathrm{reg}} = 1$, `np.linalg.lstsq` otherwise) and $\hat{\sigma}_{\mathrm{ML}}^2 = n^{\star -1}\sum v_t^2 / F_t$. Optimization warm-starts from C `scipy.signal.lfilter` Conditional Sum of Squares (`_css_objective`) and maximizes the exact Gaussian log-likelihood via bounded `L-BFGS-B` ($u \in [-5, 5]$, `ftol = 1e-12`, `gtol = 1e-6`, falling back to a zero start whenever the CSS-initialized run does not converge to a well-conditioned interior root):
  ```math
  \ell(\psi) = -\frac{1}{2}\left[n^{*}\bigl(\ln(2\pi) + 1 + \ln \hat{\sigma}_{\mathrm{ML}}^2\bigr) + \sum_{t} \ln F_t\right].
  \tag{8b}
  ```
- **Missing observations:** Uses the augmented GHP state space (`_build_augmented_ghp_ssm`, dimension $r + d + Dm$, zero-copy fast path when $d = D = 0$, diffuse variance $\kappa = 10^6$ when $d + Dm > 0$) executed in pure Rust via `jaspbayes_rs.bsts_kalman_filter`, exploiting Kalman filter linearity ($v_{\mathrm{adj}} = v_y - \sum_j \hat{\beta}_j v_{x_j}$) to profile $\hat{\beta}$ without a redundant third filter pass.

With $n_{\mathrm{coef}}$ estimated ARMA/regression parameters and $k = n_{\mathrm{coef}} + 1$ (including $\sigma^2$), `fit_sarimax` reports unbiased residual variance $\hat{\sigma}^2 = \sum e_t^2 / \max(1, n^{\star} - n_{\mathrm{coef}})$ and information criteria:

```math
\mathrm{AIC} = -2\ell + 2k,
\qquad
\mathrm{AICc} = \mathrm{AIC} + 2k\!\left(\frac{n^*}{n^* - k - 1} - 1\right),
\qquad
\mathrm{BIC} = \mathrm{AIC} + k(\ln n^* - 2).
\tag{9}
```

Standard errors are computed from the inverse central finite-difference Hessian of $-\ell(\theta)$ with respect to all $(p + q + P + Q + k_{\mathrm{reg}})$ parameters at the MLE (shrinking step size near stationarity/invertibility boundaries, with `pinv` fallback), yielding $t = \hat{\theta}_j / \mathrm{SE}_j$, two-sided Student $t$ $p$ values, and 95% CIs with $\mathrm{df} = \max(1, n^{\star} - n_{\mathrm{coef}})$.

#### Automatic Order Selection (`auto_fit_sarimax`) & Dominant Frequency (`find_dominant_frequency`)

- **Dominant Period (`periodSpecification = "dominant"`):** Fits a Yule–Walker AR($p$) model selected by AIC up to $\lfloor 10 \log_{10} n \rfloor$ on the linearly detrended longest complete segment, evaluates the AR spectrum on 500 frequencies in $[0, 0.5]$, and returns $\lfloor 1/f_{\mathrm{peak}} + 0.5 \rfloor$ whenever $\max S(f) > 10$ (else $m = 1$).
- **Hyndman–Khandakar Stepwise Search (`modelSpecification = "auto"`):** Residualizes `xreg` via OLS, chooses $D \in \lbrace 0, 1 \rbrace$ when additive decomposition seasonal strength $F_S = \max(0, 1 - \mathrm{Var}(R_t)/\mathrm{Var}(S_t + R_t)) > 0.64$ (`_choose_nsdiffs`), chooses $d \in \lbrace 0, 1, 2 \rbrace$ by repeated KPSS Level tests at $p < 0.05$ (`_choose_ndiffs`), evaluates canonical starting models subject to $p + q + P + Q \le 5$ (and $p < m$, $q < m$ when seasonal orders are active), rejects candidates with near-unit-circle AR/MA/SAR/SMA characteristic roots ($\min |z| < 1.01$) or non-positive-definite numerical Hessians / non-finite SEs (matching R `forecast:::myarima` and `forecast:::checkarima`, evaluating the numerical Hessian lazily only when a candidate improves upon the best IC found so far), and performs greedy first-improvement $\pm 1$ stepwise local search (capped at 94 models) minimizing `aicc`/`aic`/`bic`.

#### Residual Diagnostics & Multi-Step Forecasting

- **Ljung–Box Portmanteau Test (`compute_ljung_box_step`):** Evaluates $Q(h) = n(n + 2)\sum_{k=1}^{h} r_k^2 / (n - k)$ against $\chi^2_{h - \mathrm{fitdf}}$ ($\mathrm{fitdf} = p + q$) for every integer lag $h \in \lbrace \mathrm{fitdf} + 1, \dots, h_{\max} \rbrace$.
- **Forecasting (`forecast_sarimax`):** Runs the augmented GHP Kalman filter (`jaspbayes_rs.bsts_kalman_filter`) over the observed series extended by $h$ `None` observations with $\sigma^2 = \hat{\sigma}^2$, adding deterministic mean/drift/future-covariate terms $X_{\mathrm{fut}}\hat{\beta}$ to obtain exact forecast means $\hat{y}_{T+j \mid T}$, standard errors $\sqrt{F_{T+j}}$, and normal 80% ($\pm z_{0.90}$) and 95% ($\pm z_{0.975}$) prediction intervals.

---

### 1.4 Spectral Density Estimation (`SpectralTimeSeries`)

`spec_pgram` implements R `stats::spec.pgram` on the completed series of length $n_0$:

1. **Detrend / Demean & Tapering:** Optional OLS linear detrending (takes precedence over `demean`) or mean removal, followed by split cosine-bell tapering (`spec_taper`, $p \in [0, 0.5]$, $m = \lfloor n_0 p \rfloor$) with taper weights $w_j = \frac{1}{2}(1 - \cos(\pi(2j - 1)/(2m)))$ on each end and variance factors $u_2 = 1 - \frac{5}{4}p$, $u_4 = 1 - \frac{93}{64}p$.
2. **FFT Periodogram:** Zero-pads to length $n = \mathrm{nextn}(n_0; \lbrace 2, 3, 5 \rbrace)$, computes $I(\omega_j) = |X(\omega_j)|^2 / n_0$ at Fourier frequencies $\omega_j = j / n$ ($j = 1, \dots, \lfloor n/2 \rfloor$), and sets $I(0) = \frac{1}{2}(I(\omega_1) + I(\omega_{n-1}))$.
3. **Daniell / Modified Daniell Smoothing (`build_ts_kernel`, `apply_circular_kernel`):** Convolves symmetric kernels for each requested dimension $m_r \ge 1$ — Daniell $k_j = \frac{1}{2m_r + 1}$ ($|j| \le m_r$) or Modified Daniell $k_j = \frac{1}{2m_r}$ ($|j| < m_r$), $k_{\pm m_r} = \frac{1}{4m_r}$ — and applies the combined kernel circularly via FFT to $I(\omega)$.
4. **Scaled Spectrum, Bandwidth & Equivalent Degrees of Freedom:**
   ```math
   \hat{S}(\omega_j) = \frac{\tilde{I}(\omega_j)}{u_2},
   \qquad
   B = \frac{1}{n} \sqrt{\sum_{j=-M}^{M} \left(\frac{1}{12} + j^2\right) k_j},
   \qquad
   \nu = \frac{2}{\sum_{j=-M}^{M} k_j^2} \cdot \frac{u_2^2}{u_4} \cdot \frac{n_0}{n},
   \tag{10}
   ```
   reducing to $B = \frac{1}{n}\sqrt{1/12}$ and $\nu = 2 (u_2^2 / u_4)(n_0 / n)$ when unsmoothed (`kernel = False`).

---

## 2. QML Option Mapping & Defaults

| Analysis / Group | QML Option(s) | Python Field(s) | Defaults | Role & Dispatch |
|---|---|---|---|---|
| **Shared Time & Filter** | `dependent`, `time`, `filter`, `filterBy`, `rowStart`, `rowEnd`, `timeStart`, `timeEnd`, `dateStart`, `dateEnd` | Snake-case equivalents | `""`, `""`, `False`, `"row"`, `1`, `100`, `1.0`, `100.0`, `""`, `""` | Dispatched to `prepare_time_series_step` in all four analyses. |
| **Descriptives** | `descriptivesTableTransposed`, `timeSeriesPlot` (+ `Type`, `Distribution`), `lagPlot` (+ `Lag`, `RegressionLine`, `RegressionType`, `RegressionCi`, `RegressionCiLevel`), `acf` / `pacf` (+ `NaAction`, `MaxLag`, `ZeroLag`, `Ci`, `CiLevel`, `CiType`) | Snake-case equivalents in `DescriptivesTimeSeriesOptions` | Transposed `False`, TS plot `True`/`"both"`/`"none"`, Lag `False`/`1`/`True`/`"smooth"`/`True`/`0.95`, ACF/PACF `False`/`"listwise"`/`10`/`False`/`True`/`0.95`/`"whiteNoise"` | Computes summary table, TS plot, lag plot, and ACF/PACF stem plots. |
| **Stationarity (Tests)** | `adfTest`, `ppTestRegressionCoefficient`, `ppTestStudentized`, `kpssLevel`, `kpssTrend`, `testNaAction` | Snake-case equivalents | All tests `False`, `"listwise"` | Runs Eqs. `(4)`–`(6)` via `compute_stationarity_tests_step`. |
| **Stationarity (Transforms)** | `log` (`logBase`), `root` (`rootIndex`), `boxCox` (`boxCoxLambdaSpecification`, `boxCoxLambda`), `detrend` (`polynomialSpecification`, `polynomialSpecificationAutoMax`, `polynomialSpecificationAutoIc`, `detrendPoly`), `difference` (`differenceLag`, `differenceOrder`), `transformationSavedToData`, `transformationColumn` | Snake-case equivalents in `StationarityTimeSeriesOptions` | All `False`; `"10"`, `"square"`, `"auto"`/`0.0`, `"auto"`/`5`/`"aic"`/`1`, `1`/`1` | Applies sequential pipeline (`transform_series_step`) and optional `report.output_column`. |
| **ARIMA (Model)** | `covariates`, `intercept`, `seasonal`, `periodSpecification`, `m`, `modelSpecification`, `modelSpecificationAutoIc`, `p`, `d`, `q`, `P`, `D`, `Q` | Snake-case + uppercase `P`, `D`, `Q` | `[]`, `True`, `False`, `"custom"`, `12`, `"auto"`, `"aicc"`, all orders `0` | Fits `fit_sarimax` or `auto_fit_sarimax` via `fit_arima_step`. |
| **ARIMA (Diagnostics & Forecast)** | `residualTimeSeries` (+ `Type`, `Distribution`), `residualQQ`, `residualAcf` (+ `NaAction`, `ZeroLag`, `Ci`, `CiLevel`), `residualLjungBox` (+ `NaAction`), `ljungBoxSignificanceLevel`, `residualMaxLag`, `residualSavedToData`, `residualColumn`, `forecastLength`, `forecastSaveToDataset`, `forecastSave`, `forecastTimeSeries` (+ `Type`, `Observed`), `forecastTable` | Snake-case (`residual_qq` aliased to `residualQQ`) | All plots `False`, `0.05`, `10`, `0`, observed `True` | Emits diagnostic plots, saved residual column, forecast fan plot, forecast table, and `output_dataset`. |
| **Spectral** | `naAction`, `kernel`, `kernelMethod`, `kernelTerm` (`kernelDimension`), `taper`, `whiteNoise`, `pinkNoise`, `brownNoise`, `detrend`, `demean` | Snake-case equivalents in `SpectralTimeSeriesOptions` | `"listwise"`, `False`, `"daniell"`, `[{"kernelDimension": 1}]`, `0.0`, all `False` | Evaluates Eq. `(10)` (`compute_spectral_step`) and log-log PSD chart (`build_psd_plot_step`). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Strict Time / Date interpretation (`prepare_time_series_step`):** Parses `time` via `jasp.interpret_time_values`. Missing, inconsistent, ambiguous date formats, or conflicting decimal/year-month strings trigger an explicit warning callout and fall back cleanly to spreadsheet row order. Valid unsorted times are stably sorted `(t_vals[k], k)` (preserving row order among ties) while retaining full raw arrays and base `__row_id`s so ARIMA future covariate lookup and `output_column` writes align with the spreadsheet. Date end filters without a time-of-day component use exclusive next-day bounds (`end + 86400s`).
2. **Complete-series guardrails (`complete_series`):** Rejects any infinite values, empty series, fewer than 2 retained observations, or zero-variance segments. Missing values are either dropped (`"listwise"`) or reduced to the longest contiguous finite block (`"longest"`), emitting an informative note whenever observations are omitted. Factor ordering does not apply (all variables are numeric scale or time/date).
3. **Analysis-specific guardrails:**
   - Stationarity rejects non-positive values for `log`, negative values for `root`, and warns via cell footnotes when polynomial detrending invalidates unit-root or KPSS Level $p$ values.
   - ARIMA rejects missing/non-finite covariates, seasonal orders $P + D + Q > 0$ when $m = 1$, Ljung–Box `max_lag <= p + q` or `>= n`, and forecasting with covariates when fewer than `forecastLength` future covariate rows exist after the final modeled row.
   - Spectral rejects non-positive frequencies or power values before log-log plotting and fails gracefully if series length $\le 2M$.
4. **Granular `@jasp.step(cache="auto")` boundaries:** `prepare_time_series_step`, `compute_ts_descriptives_step`, `transform_series_step`, `compute_stationarity_tests_step`, `fit_arima_step`, `compute_ljung_box_step`, `build_arima_forecast_step`, `compute_spectral_step`, and plot builders (`build_ts_plot_step`, `build_lag_plot_step`, `build_acf_pacf_step`, `build_psd_plot_step`) isolate heavy fitting from plot/table toggles on minimal `data.select(...)` projections, decoding display names via `data.display_name(...)`.

---

## 4. Output Tables, Plots & Footnotes

- **`DescriptivesTimeSeries`:** `ts_descriptives` (*Descriptive Statistics*, standard or transposed with semantic currency/percent/unit formatting), `ts_plot` (*Time Series Plot* with optional right marginal density/histogram and `_row_id` selection), `ts_lag_plot` (*Lag Plot*), `ts_acf_plot` (*Autocorrelation Function*), and `ts_pacf_plot` (*Partial Autocorrelation Function*).
- **`StationarityTimeSeries`:** `stationarity_ts_plot` (*Time Series Plot*), `stationarity_tests` (*Stationarity Tests*: `Test`, `Statistic`, `Truncation lag parameter`, `p`, `H₀`, with `<` / `>` bound footnotes and polynomial-detrending validity warnings), `stationarity_acf_plot`, `stationarity_pacf_plot`, `stationarity_poly_table` (*Detrend using linear regression*, auto mode showing `Degree`, `AIC`, `BIC`), plus optional `report.output_column("transformed", ...)`.
- **`ARIMATimeSeries`:** `arima_ts_plot` (*Observed Time Series Plot*), `arima_model_summary` (*Model Summary*: `σ²`, `Log-Likelihood`, `AICc`, `AIC`, `BIC`, with seasonal period footnote), `arima_coefficients` (*Coefficients*: `Intercept`, `Drift`, `AR(i)`, `MA(i)`, `seasonal AR(j)`, `seasonal MA(j)`, covariates, with `Estimate`, `Standard Error`, `t`, `p`, `95% CI` and fitted order footnote), `arima_resid_diagnostics` section (`Time Series Plot`, `Autocorrelation Function Plot`, `Ljung-Box Plot` with horizontal $\alpha$ rule, `Q-Q Plot`), `arima_forecast_plot` (80% & 95% shaded fan bands), `arima_forecasts` table, optional `report.output_column("residuals", ...)`, and optional `report.output_dataset("forecasts", ...)`.
- **`SpectralTimeSeries`:** `spectral_density` (*Spectral Density*: `Bandwidth` with missing-value footnote if applicable) and `spectral_psd_plot` (*Power Spectral Density Plot* plotting $\ln(\text{Power})$ vs. $\ln(\text{Frequency})$ with optional White $0$, Pink $-\ln f$, and Brown $-2\ln f$ noise reference lines).

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

| Area | `jaspTimeSeries` R / `forecast` / `tseries` / `stats` | NEO `jasp-time-series` (`arima.py`, `stationarity.py`, `spectral.py`) |
|---|---|---|
| **SARIMAX Kalman engine & missing values** | `forecast::Arima` delegates to C `stats::arima` (Gardner–Harvey–Phillips Kalman filter with `optim(..., method="BFGS")` and `CSS-ML`). | Uses an in-place $O(n r^2)$ GHP companion filter switching to a single C `scipy.signal.lfilter` steady-state IIR pass with exact profiled Kalman GLS for complete series and pure-Rust `jaspbayes_rs.bsts_kalman_filter` for missing values and forecasting; `L-BFGS-B` optimizes from CSS warm starts with zero-start fallback. |
| **`auto.arima` seasonal differencing test** | `forecast::nsdiffs` uses STL seasonal strength (`F_S > 0.64`) or OCSB/Canova–Hansen tests. | Uses classical centered moving-average additive decomposition seasonal strength $F_S > 0.64$ (`_choose_nsdiffs`), avoiding external LOESS-STL dependencies while matching `D in {0, 1}` decisions on standard seasonal benchmarks. |
| **Saved columns & forecast datasets** | `jaspTimeSeries` writes columns/CSVs via `jaspBase::.addColumn` and disk exports. | Uses NEO `report.output_column(..., row_ids=base_rids)` (exact row alignment even under sorting/filtering) and live `report.output_dataset("forecasts", ...)`. |
| **Time series & diagnostic graphics** | Static `ggplot2` plots in R. | Theme-free interactive Vega-Lite v6 charts with `_row_id` selection tooltips, semantic currency/date axis formatting, and clipped marks. |
