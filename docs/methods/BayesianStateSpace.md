# Methods Card: Bayesian Gaussian State Space Models (`bayesianStateSpace`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, data preprocessing, factor-level ordering, tables, plots, and footnotes in `jasp-time-series` (`src/jasp_time_series/bayesian_state_space.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 10: Bayesian Structural Time Series](../../../../../tmp/jaspbayes-rs/docs/methods/10-bsts.md)) and shared Bayesian workflow conventions in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `bayesianStateSpace`
- **Source:** `python/modules/jasp-time-series/src/jasp_time_series/bayesian_state_space.py`, `_common.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`: `fit_bsts`, `predict_bsts`, `summarize_bsts`, `bsts_suggest_burn`) — Chapter 10 Equations `(0.0)`–`(0.3)`, `(1.1)`–`(1.5)`, `(2.1)`–`(2.6)`, `(3.1)`–`(3.3)`, `(4.1)`–`(4.3)`
- **Reference R Implementation:** `jaspTimeSeries` (`R/bayesianStateSpace.R`) + `bsts 0.9.11`, `Boom 0.9.16`, `BoomSpikeSlab 1.2.7`

---

## 1. Statistical Model & Components

Given an ordered univariate time series $y_0, \dots, y_{T-1}$ (missing responses allowed and encoded as `None` / `NaN`) and optional static regression design matrix $X \in \mathbb{R}^{T \times K}$, `bayesianStateSpace` fits the linear-Gaussian Bayesian Structural Time Series (BSTS) model (Chapter 10, Eq. `(0.0)`):

```math
\begin{aligned}
y_t &= \sum_{c=1}^{C} Z_{c, t}^\top \alpha_{c, t} + x_t^\top \beta + \varepsilon_t,
& \varepsilon_t &\stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}\!\left(0,\, \sigma_\varepsilon^2\right), \\
\alpha_{c, t+1} &= T_{c, t}\alpha_{c, t} + R_{c, t}\eta_{c, t},
& \eta_{c, t} &\stackrel{\mathrm{ind}}{\sim} \mathcal{N}\!\left(0,\, Q_{c, t}\right),
\end{aligned}
```

combining any non-empty subset of the six supported state components (Chapter 10, Eqs. `(2.1)`–`(2.6)`):
- **Local Level** (`localLevelComponent`), **Local Linear Trend** (`localLinearTrendComponent`), **Semi-Local Linear Trend** (`semiLocalLinearTrendComponent`);
- **Autoregressive** (`autoregressiveComponent`: fixed order `Ar` or spike-and-slab `AutoAr`);
- **Seasonalities** (`seasonalities`: arbitrary list of stochastic dummy seasonal blocks with custom `number`, `duration`, `SdPrior`, and `NormalPrior`);
- **Dynamic Regression** (`dynamicRegressionComponent`: random-walk time-varying slopes on all non-intercept predictor columns).

Static predictors (`covariates`, `fixedFactors`, and `modelTerms` interactions) use Zellner / diagonal-shrunk spike-and-slab variable selection with exact collapsed truncated Normal–Inverse-Gamma marginal likelihoods (Chapter 10, Eqs. `(3.1)`–`(3.3)`). Joint latent states are drawn via Joseph-stabilized forward Kalman filtering and zero-refactor Durbin–Koopman simulation smoothing (Chapter 10, Eqs. `(1.1)`–`(1.5)`).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `dependent` | `dependent` | `""` | Scale response $y_t$; missing entries are retained as `NaN` and filtered cleanly via Eq. `(1.1)`. |
| `time` | `time` | `""` | Optional ordering variable (numeric or strict ISO/unambiguous date/datetime). Sorts rows stably; ignored with warning if missing or ambiguous. |
| `covariates`, `fixedFactors`, `modelTerms` | `covariates`, `fixed_factors`, `model_terms` | `[]`, `[]`, `[]` | Treatment-coded static design matrix $X$ (intercept + main effects + interactions). Terms flagged `isNuisance: true` receive prior inclusion probability $\pi_j = 1$. |
| `expectedPredictors` | `expected_predictors` | `1.0` | `expected_model_size` in Eq. `(3.1)`; sets default $\pi_j = \min(1, m_{\mathrm{exp}} / K)$ for non-nuisance columns. |
| `localLevelComponent` | `local_level_component` | `True` | Appends `local_level` component (Chapter 10, Eq. `(2.1)`). |
| `localLinearTrendComponent` | `local_linear_trend_component` | `False` | Appends `local_linear_trend` component (Chapter 10, Eq. `(2.2)`). |
| `semiLocalLinearTrendComponent` | `semi_local_linear_trend_component` | `False` | Appends 3D `semilocal_linear_trend` component (Chapter 10, Eq. `(2.3)`). |
| `autoregressiveComponent`, `autoregressiveLagSelectionMethod`, `autoregressiveLags`, `autoregressiveMaxLags` | `autoregressive_*` | `False`, `"manual"`, `1`, `1` | `"manual"` dispatches `ar` (`lags = autoregressiveLags`); `"auto"` dispatches `auto_ar` (`lags = autoregressiveMaxLags`) (Chapter 10, Eq. `(2.5)`). |
| `dynamicRegressionComponent` | `dynamic_regression_component` | `False` | When predictors are assigned, appends `dynamic_regression` on non-intercept columns of $X$ (Chapter 10, Eq. `(2.6)`). |
| `seasonalities` | `seasonalities` | `[]` | List of `seasonal` specs (`nseasons = number`, `season_duration = duration`, optional `sigma_prior` and `initial_state_prior`, Chapter 10, Eq. `(2.4)`). |
| `mcmcDraws`, `mcmcTimeoutSeconds`, `seed` | `mcmc_draws`, `mcmc_timeout_seconds`, `seed` | `2000`, `120.0`, `1` | Passed to `fit_bsts(..., remove_intercept_ambiguity=True)` inside `@jasp.step(cache="auto")`. |
| `burninMethod`, `burninAutomaticProportion`, `burninManualDraws` | `burnin_*` | `"auto"`, `0.1`, `0` | Applied **after** the cached MCMC fit: `"auto"` calls `bsts_suggest_burn` (Chapter 10, Eq. `(4.1)`); `"manual"` uses exact integer draw count $B \in [0, M - 1]$. |
| `posteriorSummaryTable`, `posteriorSummaryConditionalEstimates`, `posteriorSummaryCiLevel` | `posterior_summary_*` | `False`, `False`, `0.95` | Emits model-averaged and conditional-on-inclusion static coefficient tables with R Type-7 equal-tailed CrIs. |
| `aggregatedStateAndErrorPlotsCiLevel`, `aggregatedStatesPlot`, `aggregatedStatesPlotObservationsShown`, `componentStatesPlot` | `aggregated_*`, `component_states_plot` | `0.95`, `False`, `False`, `False` | Theme-free Vega-Lite v6 aggregated state ribbon (+ optional `_row_id` observations) and vertically concatenated per-component 95% CrI panels. |
| `residualPlot`, `forecastErrorPlot` | `residual_plot`, `forecast_error_plot` | `False`, `False` | Posterior residuals $\sum_c Z_{c, t}^\top \alpha_{c, t} - y_t$ (matching `bsts::residuals.bsts`) and in-sample one-step prediction error ribbons. |
| `predictionHorizon` | `prediction_horizon` | `0` | Forced to `0` when covariates or fixed factors are assigned; otherwise invokes cached `predict_bsts_step` (Chapter 10, Eq. `(4.3)`). |
| `controlChartPlot`, `controlChartPeriodEnd`, `controlChartSigmaThreshold`, `controlChartProbabilisticPlot` | `control_chart_*` | `False`, `100`, `2.0`, `False` | Control-period mean/SD thresholds $\bar{\mu}_{\mathrm{ctrl}} \pm L s_{\mathrm{ctrl}}$ and posterior exceedance probability $P(\text{state}_t > \mathrm{UL} \mid y)$. |

---

## 3. Data Preprocessing, Level Ordering & Guardrails

1. **Time interpretation & stable sorting:** Reuses `prepare_time_series_step` (shared across all 5 analyses) with `filter = False`. Numeric times sort ascending; strict ISO or unambiguous `DMY`/`MDY` dates convert to UTC epoch seconds and sort chronologically; ties preserve spreadsheet row order; invalid, missing, or ambiguous `Time` values fall back to spreadsheet row order with an explicit warning callout.
2. **Factor level ordering:** Fixed factor levels are extracted via `jasp.factor_levels(series, observed_only=True)`, preserving explicit `pl.Enum` category order (never alphabetically re-sorting) and treatment-coding against the first level. Display labels use `data.display_name(col)` (`Factor (Level)` and `A * B`) so zero D11 `_end` tokens leak into tables, footnotes, or plots.
3. **Validation guardrails:**
   - Requires a non-empty `dependent` variable and at least one enabled state component (`autoregressiveComponent`, `localLevelComponent`, `localLinearTrendComponent`, `semiLocalLinearTrendComponent`, or $\ge 1$ entry in `seasonalities`).
   - Requires $\ge 2$ finite observations in `dependent` (matching `jaspTimeSeries` initialization guards for local level and semi-local linear trend).
   - Rejects covariates containing missing or non-numeric entries and fixed factors containing missing entries with explicit error messages distinguishing missing from non-numeric covariates.
   - Validates `expectedPredictors > 0`, integer `mcmcDraws >= 1`, valid burn-in (`0 < proportion <= 1` with `round(proportion * M) >= 1` for `"auto"`, or integer `0 <= burn < niter` for `"manual"`), and `2 <= controlChartPeriodEnd <= T` when control charts are requested.
4. **Step caching (`@jasp.step(cache="auto")`):** `fit_bsts_step` accepts ONLY the prepared data, component specs, static/dynamic design matrices, inclusion priors, `mcmcDraws`, `mcmcTimeoutSeconds`, and `seed`. Changing `burninMethod`, `burninAutomaticProportion`, `burninManualDraws`, `posteriorSummaryCiLevel`, `aggregatedStateAndErrorPlotsCiLevel`, control-chart parameters, or any table/plot checkbox hits CAS immediately without rerunning MCMC. Cooperative cancellation is checked inside `fit_bsts`'s progress callback via `jasp.check_cancelled()`.

---

## 4. Tables, Plots & Auxiliary Formulas

### Model Summary (`bsts_model_summary`)
Dispatches `jaspbayes_rs.summarize_bsts(fit, burn)` (Chapter 10, Eq. `(4.2)`) for Residual SD, Prediction SD, $R^2$, and Harvey's goodness of fit $R_D^2$. When $R_D^2$ is `NaN` (e.g., when $y$ has missing observations), the cell is emitted as `None` (blank) with a cell-targeted footnote.

### Inclusion Bayes Factors & Intercept Absorption (`bsts_coefficients`, `bsts_coefficients_conditional`)
For each static design column $j$ with prior inclusion probability $\pi_j$ and retained-draw posterior inclusion frequency $\hat{p}_j = M_{\mathrm{ret}}^{-1}\sum_{m=B}^{M-1}\mathbb{I}(\beta_j^{(m)} \neq 0)$:

```math
\mathrm{BF}_{\mathrm{incl}, j} = \frac{\hat{p}_j / (1 - \hat{p}_j)}{\pi_j / (1 - \pi_j)}.
```

- When a level component (`local_level`, `local_linear_trend`, or `semilocal_linear_trend`) is present, `fit_bsts` absorbs the all-ones intercept column into the trend state and sets its draws to zero (Chapter 10, Section 4.1); all numeric cells in that row are emitted as `None` with an explanatory footnote.
- Without a level component, the intercept is forced into the null model ($\pi_0 = 1$, blank $\mathrm{BF}_{\mathrm{incl}}$ with footnote), matching `jaspTimeSeries`.
- Boundary cases ($\pi_j \in \lbrace 0, 1 \rbrace$ or $\hat{p}_j \in \lbrace 0, 1 \rbrace$) blank $\mathrm{BF}_{\mathrm{incl}}$ and attach targeted footnotes.
- Credible intervals in both tables and all state/error plots use exact R Type-7 linear quantile interpolation (`jasp_stats.r_quantile(..., qtype=7)`).

### Control Charts (`bsts_control_threshold_plot`, `bsts_control_probability_plot`)
Given aggregated state draws $S^{(m)}_t = \sum_c Z_{c, t}^\top \alpha_{c, t}^{(m)}$ over retained draws $m \in \lbrace B, \dots, M - 1 \rbrace$, posterior mean trajectory $\bar{S}_t$, and control period $t \in \lbrace 0, \dots, T_{\mathrm{ctrl}} - 1 \rbrace$:

```math
\bar{\mu}_{\mathrm{ctrl}} = \frac{1}{T_{\mathrm{ctrl}}}\sum_{t=0}^{T_{\mathrm{ctrl}} - 1} \bar{S}_t,
\qquad
s_{\mathrm{ctrl}} = \sqrt{\frac{1}{T_{\mathrm{ctrl}} - 1}\sum_{t=0}^{T_{\mathrm{ctrl}} - 1} (\bar{S}_t - \bar{\mu}_{\mathrm{ctrl}})^2},
\qquad
\mathrm{UL} = \bar{\mu}_{\mathrm{ctrl}} + L s_{\mathrm{ctrl}},
\qquad
\mathrm{LL} = \bar{\mu}_{\mathrm{ctrl}} - L s_{\mathrm{ctrl}}.
```

The threshold plot overlays dashed horizontal lines at $\mathrm{UL}$ and $\mathrm{LL}$ with a note reporting the first time point where the lower 95% CrI bound exceeds $\mathrm{UL}$; the probability plot displays $\hat{P}(S_t > \mathrm{UL} \mid y) = M_{\mathrm{ret}}^{-1}\sum_{m=B}^{M-1}\mathbb{I}(S^{(m)}_t > \mathrm{UL})$.

---

## 5. Known Differences vs. `jaspTimeSeries` R & `bsts 0.9.11`

| Area | `jaspTimeSeries` R + `bsts 0.9.11` | `jasp-time-series` + `jaspBayesCore` |
|---|---|---|
| **MCMC Engine & Kalman Filtering** | `bsts 0.9.11` / `Boom 0.9.16` C++ (two Kalman passes + third pass on draw recording; Mersenne Twister). | `jaspBayesCore` Rust Joseph-stabilized Kalman filter + zero-refactor Durbin–Koopman smoother (1 forward filter per draw, `ChaCha8Rng`, cooperative cancellation; ~60–100x faster on AR models). See Chapter 10, Section 7 for exact `SemilocalLinearTrend` and truncated SSVS marginal-odds refinements. |
| **Dynamic Regression Design Matrix** | `bsts::AddDynamicRegression(ss, formula, data)` passes the R formula directly to `bsts`. | Passes all non-intercept columns of the compiled static design matrix $X$ to `dynamic_regression`, avoiding rank-1 intercept collinearity with trend components. |
| **Interactive Plotting & Selection** | Static `ggplot2` / `jaspGraphs` PNGs. | Theme-free Vega-Lite v6 specifications with `_row_id` brush/click observation selection on Aggregated State plots and independent per-panel y-scales on Component State plots. |
| **Burn-in & Plot Re-rendering** | Invalidates `jaspResults` child states selectively inside the R process. | Content-addressed `@jasp.step(cache="auto")` separates `fit_bsts_step` from burn-in, CI width, tables, control limits, and plots across process restarts. |
