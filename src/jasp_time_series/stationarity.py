"""Stationarity Tests & Transformations (`StationarityTimeSeries`) for `jaspTimeSeriesNeo`.

Exact pure-Python/NumPy/SciPy implementation matching `tseries 0.10.59` (`adf.test`, `pp.test`,
`kpss.test`), `forecast 9.0.0` (`BoxCox` / Guerrero `BoxCox.lambda`), and `jaspTimeSeries`.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import optimize

import jasp

from ._common import (
    build_acf_pacf_step,
    build_ts_plot_step,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    column_meta_to_dict,
    complete_series,
    extract_qml_types,
    normalize_ci_level,
    prepare_time_series_step,
    unwrap_jasp_float,
)


# ── Options Model (1:1 parity with StationarityTimeSeries.qml) ───────────────


class StationarityTimeSeriesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    time: str = ""
    time_types: list[str] = Field(default_factory=list, alias="time.types")

    # Stationarity tests
    adf_test: bool = Field(default=False, alias="adfTest")
    pp_test_regression_coefficient: bool = Field(default=False, alias="ppTestRegressionCoefficient")
    pp_test_studentized: bool = Field(default=False, alias="ppTestStudentized")
    kpss_level: bool = Field(default=False, alias="kpssLevel")
    kpss_trend: bool = Field(default=False, alias="kpssTrend")
    test_na_action: Literal["listwise", "longest"] = Field(default="listwise", alias="testNaAction")

    # Filtering
    filter: bool = False
    filter_by: Literal["row", "time", "date"] = Field(default="row", alias="filterBy")
    row_start: Any = Field(default=1, alias="rowStart")
    row_end: Any = Field(default=100, alias="rowEnd")
    time_start: Any = Field(default=1.0, alias="timeStart")
    time_end: Any = Field(default=100.0, alias="timeEnd")
    date_start: str = Field(default="", alias="dateStart")
    date_end: str = Field(default="", alias="dateEnd")

    # Transformations
    log: bool = False
    log_base: Literal["10", "e"] = Field(default="10", alias="logBase")
    root: bool = False
    root_index: Literal["square", "cube"] = Field(default="square", alias="rootIndex")
    box_cox: bool = Field(default=False, alias="boxCox")
    box_cox_lambda_specification: Literal["auto", "custom"] = Field(
        default="auto", alias="boxCoxLambdaSpecification"
    )
    box_cox_lambda: float = Field(default=0.0, ge=-5.0, le=5.0, alias="boxCoxLambda")
    detrend: bool = False
    polynomial_specification: Literal["auto", "custom"] = Field(
        default="auto", alias="polynomialSpecification"
    )
    polynomial_specification_auto_max: int = Field(
        default=5, ge=1, le=10, alias="polynomialSpecificationAutoMax"
    )
    polynomial_specification_auto_ic: Literal["aic", "bic"] = Field(
        default="aic", alias="polynomialSpecificationAutoIc"
    )
    detrend_poly: int = Field(default=1, ge=1, le=10, alias="detrendPoly")
    difference: bool = False
    difference_lag: int = Field(default=1, ge=1, alias="differenceLag")
    difference_order: int = Field(default=1, ge=1, alias="differenceOrder")
    transformation_saved_to_data: bool = Field(default=False, alias="transformationSavedToData")
    transformation_column: str = Field(default="", alias="transformationColumn")

    # Plots
    time_series_plot: bool = Field(default=True, alias="timeSeriesPlot")
    time_series_plot_type: Literal["points", "line", "both"] = Field(
        default="both", alias="timeSeriesPlotType"
    )
    time_series_plot_distribution: Literal["density", "histogram", "none"] = Field(
        default="none", alias="timeSeriesPlotDistribution"
    )

    acf: bool = False
    acf_na_action: Literal["listwise", "longest"] = Field(default="listwise", alias="acfNaAction")
    acf_max_lag: int = Field(default=10, ge=1, alias="acfMaxLag")
    acf_zero_lag: bool = Field(default=False, alias="acfZeroLag")
    acf_ci: bool = Field(default=True, alias="acfCi")
    acf_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="acfCiLevel")
    acf_ci_type: Literal["whiteNoise", "movingAverage"] = Field(
        default="whiteNoise", alias="acfCiType"
    )

    pacf: bool = False
    pacf_na_action: Literal["listwise", "longest"] = Field(default="listwise", alias="pacfNaAction")
    pacf_max_lag: int = Field(default=10, ge=1, alias="pacfMaxLag")
    pacf_ci: bool = Field(default=True, alias="pacfCi")
    pacf_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="pacfCiLevel")

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        for key, tkey in (("dependent", "dependent.types"), ("time", "time.types")):
            if key in out and tkey not in out and tkey.replace(".", "_") not in out:
                t = extract_qml_types(out[key])
                if t:
                    out[tkey] = t
        return out

    @field_validator("dependent_types", "time_types", mode="before")
    @classmethod
    def _v_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "dependent", "time", "date_start", "date_end", "transformation_column", mode="before"
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator(
        "polynomial_specification_auto_max",
        "detrend_poly",
        "difference_lag",
        "difference_order",
        "acf_max_lag",
        "pacf_max_lag",
        mode="before",
    )
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return max(1, coerce_int(v, default=1))

    @field_validator("box_cox_lambda", mode="before")
    @classmethod
    def _v_bc_lam(cls, v: Any) -> float:
        return max(-5.0, min(5.0, coerce_float(v, default=0.0)))

    @field_validator("acf_ci_level", "pacf_ci_level", mode="before")
    @classmethod
    def _v_ci(cls, v: Any) -> float:
        return normalize_ci_level(v, default=0.95)


# ── Exact `tseries 0.10.59` Unit-Root & Stationarity Tests ───────────────────


_TABLE_T = np.array([25.0, 50.0, 100.0, 250.0, 500.0, 100000.0], dtype=np.float64)
_TABLE_P_UR = np.array([0.01, 0.025, 0.05, 0.10, 0.90, 0.95, 0.975, 0.99], dtype=np.float64)

# Banerjee et al. (1993) / Fuller critical-value tables matching tseries::adf.test & pp.test verbatim
_ADF_CRIT_TABLE = -np.array(
    [
        [4.38, 3.95, 3.60, 3.24, 1.14, 0.80, 0.50, 0.15],
        [4.15, 3.80, 3.50, 3.18, 1.19, 0.87, 0.58, 0.24],
        [4.04, 3.73, 3.45, 3.15, 1.22, 0.90, 0.62, 0.28],
        [3.99, 3.69, 3.43, 3.13, 1.23, 0.92, 0.64, 0.31],
        [3.98, 3.68, 3.42, 3.13, 1.24, 0.93, 0.65, 0.32],
        [3.96, 3.66, 3.41, 3.12, 1.25, 0.94, 0.66, 0.33],
    ],
    dtype=np.float64,
)

_PP_ALPHA_CRIT_TABLE = -np.array(
    [
        [22.5, 19.9, 17.9, 15.6, 3.66, 2.51, 1.53, 0.43],
        [25.7, 22.4, 19.8, 16.8, 3.71, 2.60, 1.66, 0.65],
        [27.4, 23.6, 20.7, 17.5, 3.74, 2.62, 1.73, 0.75],
        [28.4, 24.4, 21.3, 18.0, 3.75, 2.64, 1.78, 0.82],
        [28.9, 24.8, 21.5, 18.1, 3.76, 2.65, 1.78, 0.84],
        [29.5, 25.1, 21.8, 18.3, 3.77, 2.66, 1.79, 0.87],
    ],
    dtype=np.float64,
)

_KPSS_TABLE_P = np.array([0.01, 0.025, 0.05, 0.10], dtype=np.float64)
_KPSS_LEVEL_CRIT = np.array([0.739, 0.574, 0.463, 0.347], dtype=np.float64)
_KPSS_TREND_CRIT = np.array([0.216, 0.176, 0.146, 0.119], dtype=np.float64)


def _newey_west_long_run_var(u: np.ndarray, lag: int) -> float:
    """Exact port of `tseries_pp_sum`: `sum(u^2)/n + (2/n) * sum_{i=1}^l (1 - i/(l+1)) sum u_t u_{t-i}`."""
    n = len(u)
    s2 = float(np.dot(u, u)) / float(n)
    if lag <= 0:
        return s2
    acc = 0.0
    for i in range(1, lag + 1):
        w = 1.0 - float(i) / float(lag + 1)
        acc += w * float(np.dot(u[i:], u[: n - i]))
    return s2 + (2.0 / float(n)) * acc


def _interp_unit_root_pval(stat: float, n_obs: int, crit_table: np.ndarray) -> tuple[float, bool, bool]:
    """Interpolate p-value from Banerjee/Fuller critical-value table matching `approx(..., rule=2)`."""
    if not math.isfinite(stat):
        return (math.nan, False, False)
    crit_n = np.array(
        [float(np.interp(float(n_obs), _TABLE_T, crit_table[:, j])) for j in range(crit_table.shape[1])],
        dtype=np.float64,
    )
    # `crit_n` is increasing (from -4.38 up to -0.15)
    pval = float(np.interp(stat, crit_n, _TABLE_P_UR))
    smaller = bool(stat < crit_n[0])
    greater = bool(stat > crit_n[-1])
    return (pval, smaller, greater)


def adf_test(
    x: np.ndarray,
    *,
    k: int | None = None,
) -> dict[str, Any]:
    """Exact port of `tseries::adf.test(x, alternative='stationary', k=trunc((length(x)-1)^(1/3)))`."""
    arr = np.asarray(x, dtype=np.float64)
    n_x = len(arr)
    if n_x < 4 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("ADF test requires at least 4 finite observations.")
    lag = int(math.floor((n_x - 1) ** (1.0 / 3.0))) if k is None else int(k)
    if lag < 0:
        raise ValueError("Lag order must be non-negative.")

    k_emb = lag + 1
    y_diff = np.diff(arr)
    n = len(y_diff)
    if n <= k_emb + 2:
        raise ValueError("Time series is too short for the ADF regression.")

    # R `embed(y, k_emb)`: row i is [y[i + k_emb - 1], y[i + k_emb - 2], ..., y[i]]
    n_rows = n - k_emb + 1
    yt = y_diff[k_emb - 1 :]
    xt1 = arr[k_emb - 1 : n]
    tt = np.arange(k_emb, n + 1, dtype=np.float64)

    cols = [np.ones(n_rows, dtype=np.float64), xt1, tt]
    for j in range(1, k_emb):
        cols.append(y_diff[k_emb - 1 - j : n - j])
    X = np.column_stack(cols)
    p_cols = X.shape[1]
    if n_rows <= p_cols:
        raise ValueError("Insufficient degrees of freedom for ADF regression.")

    beta, _, rank, _ = np.linalg.lstsq(X, yt, rcond=None)
    if rank < p_cols:
        raise ValueError("Singularities in ADF regression.")
    resid = yt - X @ beta
    df_resid = n_rows - p_cols
    s2 = float(np.dot(resid, resid)) / float(df_resid)
    xtx_inv = np.linalg.inv(X.T @ X)
    se_xt1 = math.sqrt(max(0.0, s2 * float(xtx_inv[1, 1])))
    if se_xt1 <= 0.0 or not math.isfinite(se_xt1):
        raise ValueError("Zero standard error in ADF regression.")
    stat = float(beta[1]) / se_xt1
    pval, smaller, greater = _interp_unit_root_pval(stat, n, _ADF_CRIT_TABLE)
    return {
        "statistic": stat,
        "lag": lag,
        "p": pval,
        "smaller": smaller,
        "greater": greater,
    }


def pp_test(
    x: np.ndarray,
    *,
    test_type: Literal["Z(alpha)", "Z(t_alpha)"] = "Z(alpha)",
    lshort: bool = True,
) -> dict[str, Any]:
    """Exact port of `tseries::pp.test(x, alternative='stationary', type=..., lshort=TRUE)`."""
    arr = np.asarray(x, dtype=np.float64)
    n_x = len(arr)
    if n_x < 5 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("Phillips-Perron test requires at least 5 finite observations.")

    yt = arr[1:]
    yt1 = arr[:-1]
    n = len(yt)
    tt = np.arange(1, n + 1, dtype=np.float64) - 0.5 * float(n)
    X = np.column_stack([np.ones(n, dtype=np.float64), tt, yt1])

    beta, _, rank, _ = np.linalg.lstsq(X, yt, rcond=None)
    if rank < 3 or n <= 3:
        raise ValueError("Singularities in Phillips-Perron regression.")
    u = yt - X @ beta
    ssqru = float(np.dot(u, u)) / float(n)

    lag = int(math.floor((4.0 if lshort else 12.0) * ((float(n) / 100.0) ** 0.25)))
    ssqrtl = _newey_west_long_run_var(u, lag)
    if ssqrtl <= 0.0 or not math.isfinite(ssqrtl):
        raise ValueError("Non-positive long-run variance in Phillips-Perron test.")

    t_seq = np.arange(1, n + 1, dtype=np.float64)
    n2 = float(n) * float(n)
    sum_yt1 = float(np.sum(yt1))
    sum_yt1_sq = float(np.dot(yt1, yt1))
    sum_yt1_t = float(np.dot(yt1, t_seq))
    trm1 = n2 * (n2 - 1.0) * sum_yt1_sq / 12.0
    trm2 = float(n) * (sum_yt1_t ** 2)
    trm3 = float(n) * (float(n) + 1.0) * sum_yt1_t * sum_yt1
    trm4 = (float(n) * (float(n) + 1.0) * (2.0 * float(n) + 1.0) * (sum_yt1 ** 2)) / 6.0
    dx = trm1 - trm2 + trm3 - trm4
    if dx <= 0.0 or not math.isfinite(dx):
        raise ValueError("Non-positive denominator Dx in Phillips-Perron test.")

    alpha = float(beta[2])
    if test_type == "Z(alpha)":
        stat = float(n) * (alpha - 1.0) - (float(n) ** 6) / (24.0 * dx) * (ssqrtl - ssqru)
        crit_table = _PP_ALPHA_CRIT_TABLE
    else:
        s2_ols = float(np.dot(u, u)) / float(n - 3)
        xtx_inv = np.linalg.inv(X.T @ X)
        se_alpha = math.sqrt(max(0.0, s2_ols * float(xtx_inv[2, 2])))
        if se_alpha <= 0.0 or not math.isfinite(se_alpha):
            raise ValueError("Zero standard error in Phillips-Perron studentized test.")
        tstat = (alpha - 1.0) / se_alpha
        stat = math.sqrt(ssqru) / math.sqrt(ssqrtl) * tstat - (float(n) ** 3) / (
            4.0 * math.sqrt(3.0) * math.sqrt(dx) * math.sqrt(ssqrtl)
        ) * (ssqrtl - ssqru)
        crit_table = _ADF_CRIT_TABLE

    pval, smaller, greater = _interp_unit_root_pval(stat, n, crit_table)
    return {
        "statistic": float(stat),
        "lag": lag,
        "p": pval,
        "smaller": smaller,
        "greater": greater,
    }


def kpss_test(
    x: np.ndarray,
    *,
    null: Literal["Level", "Trend"] = "Level",
    lshort: bool = True,
) -> dict[str, Any]:
    """Exact port of `tseries::kpss.test(x, null=..., lshort=TRUE)`."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 3 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("KPSS test requires at least 3 finite observations.")

    if null == "Trend":
        t = np.arange(1, n + 1, dtype=np.float64)
        X = np.column_stack([np.ones(n, dtype=np.float64), t])
        beta, *_ = np.linalg.lstsq(X, arr, rcond=None)
        e = arr - X @ beta
        crit = _KPSS_TREND_CRIT
    else:
        e = arr - float(np.mean(arr))
        crit = _KPSS_LEVEL_CRIT

    s = np.cumsum(e)
    eta = float(np.dot(s, s)) / float(n * n)
    lag = int(math.floor((4.0 if lshort else 12.0) * ((float(n) / 100.0) ** 0.25)))
    s2 = _newey_west_long_run_var(e, lag)
    if s2 <= 0.0 or not math.isfinite(s2):
        raise ValueError("Non-positive long-run variance in KPSS test.")

    stat = eta / s2
    # `crit` is descending ([0.739, 0.574, 0.463, 0.347] -> p = [0.01, 0.025, 0.05, 0.10])
    # Reverse for np.interp (ascending x)
    pval = float(np.interp(stat, crit[::-1], _KPSS_TABLE_P[::-1]))
    smaller = bool(stat > crit[0])
    greater = bool(stat < crit[-1])
    return {
        "statistic": float(stat),
        "lag": lag,
        "p": pval,
        "smaller": smaller,
        "greater": greater,
    }


# ── Transformations (Log, Root, Box-Cox Guerrero, Poly Detrend, Difference) ──


def _guerrero_cv(lam: float, x: np.ndarray, period: int = 2) -> float:
    """Exact port of `forecast:::guer.cv`."""
    nobsf = len(x)
    nyr = nobsf // period
    if nyr < 2:
        return math.inf
    nobst = nyr * period
    mat = x[nobsf - nobst : nobsf].reshape(nyr, period)  # each row is one block of length `period`
    means = np.nanmean(mat, axis=1)
    sds = np.nanstd(mat, axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = sds / np.power(means, 1.0 - lam)
    fin = ratios[np.isfinite(ratios)]
    if len(fin) < 2:
        return math.inf
    m_rat = float(np.mean(fin))
    if m_rat == 0.0 or not math.isfinite(m_rat):
        return math.inf
    return float(np.std(fin, ddof=1)) / m_rat


def boxcox_lambda_guerrero(x: np.ndarray, *, lower: float = -0.9, upper: float = 2.0, freq: int = 1) -> float:
    """Exact port of `forecast::BoxCox.lambda(x, method='guerrero', lower=-0.9, upper=2)`."""
    arr = np.asarray(x, dtype=np.float64)
    if bool(np.any(arr[np.isfinite(arr)] <= 0.0)):
        lower = max(lower, 0.0)
    if len(arr) <= 2 * freq:
        return 1.0
    period = max(2, int(round(freq)))
    if len(arr) // period < 2:
        return 1.0
    res = optimize.minimize_scalar(
        _guerrero_cv,
        bounds=(lower, upper),
        args=(arr, period),
        method="bounded",
        options={"xatol": 1e-8},
    )
    return float(res.x) if math.isfinite(float(res.x)) else 1.0


def apply_boxcox(x: np.ndarray, lam: float | Literal["auto"]) -> tuple[np.ndarray, float]:
    """Exact port of `forecast::BoxCox(x, lambda)`."""
    arr = np.asarray(x, dtype=np.float64).copy()
    if lam == "auto":
        lam_val = boxcox_lambda_guerrero(arr, lower=-0.9, upper=2.0)
    else:
        lam_val = float(lam)
    if lam_val < 0.0:
        arr[arr < 0.0] = math.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        if lam_val == 0.0:
            out = np.where(arr > 0.0, np.log(arr), np.nan)
        else:
            out = (np.sign(arr) * np.power(np.abs(arr), lam_val) - 1.0) / lam_val
    return out, lam_val


def _fit_poly_detrend(y: np.ndarray, degree: int) -> dict[str, Any]:
    """Fit OLS polynomial of degree `d` on step `1..T` matching R `lm(y ~ poly(step, d))` + AIC/BIC."""
    n_total = len(y)
    steps = np.arange(1, n_total + 1, dtype=np.float64)
    mask = np.isfinite(y)
    y_obs = y[mask]
    t_obs = steps[mask]
    n = len(y_obs)
    if n <= degree + 1:
        raise ValueError(f"Not enough finite observations ({n}) for polynomial degree {degree}.")

    # Center and scale t to [-1, 1] for conditioning (OLS fit & residuals are invariant!)
    t_min, t_max = float(t_obs.min()), float(t_obs.max())
    t_scaled = (2.0 * (t_obs - t_min) / (t_max - t_min) - 1.0) if t_max > t_min else np.zeros(n)
    if degree == 0:
        X = np.ones((n, 1), dtype=np.float64)
    else:
        X = np.vander(t_scaled, N=degree + 1, increasing=True)
    beta, *_ = np.linalg.lstsq(X, y_obs, rcond=None)
    resid = y_obs - X @ beta
    rss = float(np.dot(resid, resid))
    # Exact R stats::logLik.lm / AIC / BIC (k = p + 1 including sigma^2)
    k_params = degree + 2  # intercept + degree terms + sigma^2
    if rss <= 0.0:
        ll = math.inf
        aic = -math.inf
        bic = -math.inf
    else:
        ll = -0.5 * n * (math.log(2.0 * math.pi) + 1.0 + math.log(rss / float(n)))
        aic = -2.0 * ll + 2.0 * k_params
        bic = -2.0 * ll + math.log(float(n)) * k_params
    return {"degree": degree, "residuals": resid, "mask": mask, "aic": aic, "bic": bic}


@jasp.step(cache="auto")
def transform_series_step(
    y_list: list[float],
    do_log: bool,
    log_base: Literal["10", "e"],
    do_root: bool,
    root_index: Literal["square", "cube"],
    do_boxcox: bool,
    boxcox_spec: Literal["auto", "custom"],
    boxcox_lambda: float,
    do_detrend: bool,
    poly_spec: Literal["auto", "custom"],
    poly_auto_max: int,
    poly_auto_ic: Literal["aic", "bic"],
    detrend_poly: int,
    do_diff: bool,
    diff_lag: int,
    diff_order: int,
) -> dict[str, Any]:
    """Apply all configured transformations in exact Classic `jaspTimeSeries` order."""
    y = np.asarray(y_list, dtype=np.float64).copy()
    poly_rows: list[dict[str, Any]] | None = None
    chosen_poly_degree: int | None = None
    boxcox_used_lambda: float | None = None

    if do_log:
        fin = y[np.isfinite(y)]
        if bool(np.any(fin <= 0.0)):
            return {"error": "Data cannot be zero or negative for log transformation."}
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.log10(y) if log_base == "10" else np.log(y)

    if do_root:
        fin = y[np.isfinite(y)]
        if bool(np.any(fin < 0.0)):
            if do_log:
                return {
                    "error": (
                        "The log transformation produced negative values, so the root transformation "
                        "cannot be applied. Values between 0 and 1 have negative logarithms. "
                        "Disable either Log or Root."
                    )
                }
            return {"error": "Data cannot be negative for root transformation."}
        with np.errstate(invalid="ignore"):
            y = np.sqrt(y) if root_index == "square" else np.power(y, 1.0 / 3.0)

    if do_boxcox:
        lam_arg: float | Literal["auto"] = "auto" if boxcox_spec == "auto" else float(boxcox_lambda)
        y, boxcox_used_lambda = apply_boxcox(y, lam_arg)

    if do_detrend:
        try:
            if poly_spec == "custom":
                fit = _fit_poly_detrend(y, detrend_poly)
                y_new = y.copy()
                y_new[fit["mask"]] = fit["residuals"]
                y = y_new
                chosen_poly_degree = int(detrend_poly)
            else:
                fits = [_fit_poly_detrend(y, deg) for deg in range(0, poly_auto_max + 1)]
                poly_rows = [
                    {"degree": int(f["degree"]), "aic": float(f["aic"]), "bic": float(f["bic"])}
                    for f in fits
                ]
                best = min(fits, key=lambda f: f[poly_auto_ic])
                y_new = y.copy()
                y_new[best["mask"]] = best["residuals"]
                y = y_new
                chosen_poly_degree = int(best["degree"])
        except Exception as exc:
            return {"error": f"Detrending failed: {exc}"}

    if do_diff:
        n = len(y)
        total_shift = diff_lag * diff_order
        if total_shift >= n:
            y = np.full(n, np.nan, dtype=np.float64)
        else:
            d_arr = y.copy()
            for _ in range(diff_order):
                d_arr = d_arr[diff_lag:] - d_arr[:-diff_lag]
            padded = np.full(n, np.nan, dtype=np.float64)
            padded[n - len(d_arr) :] = d_arr
            y = padded

    return {
        "error": None,
        "y": [math.nan if not math.isfinite(v) else float(v) for v in y.tolist()],
        "poly_rows": poly_rows,
        "chosen_poly_degree": chosen_poly_degree,
        "boxcox_lambda": boxcox_used_lambda,
    }


@jasp.step(cache="auto")
def compute_stationarity_tests_step(
    y_list: list[float],
    na_action: Literal["listwise", "longest"],
    run_adf: bool,
    run_pp_reg: bool,
    run_pp_stud: bool,
    run_kpss_level: bool,
    run_kpss_trend: bool,
) -> dict[str, Any]:
    """Run requested ADF, Phillips-Perron, and KPSS tests on the prepared series."""
    prep = complete_series(np.asarray(y_list, dtype=np.float64), missing_values=na_action)
    if prep["error"] is not None:
        return {"error": prep["error"], "note": None, "results": []}

    y = prep["y"]
    results: list[dict[str, Any]] = []

    if run_adf:
        try:
            r = adf_test(y)
            results.append(
                {
                    "key": "adf",
                    "test": "Augmented Dickey-Fuller t",
                    "statistic": r["statistic"],
                    "lag": r["lag"],
                    "p": r["p"],
                    "null": "Non-stationary",
                    "smaller": r["smaller"],
                    "greater": r["greater"],
                }
            )
        except Exception:
            return {"error": "The ADF test failed.", "note": prep["note"], "results": []}

    if run_pp_reg:
        try:
            r = pp_test(y, test_type="Z(alpha)")
            results.append(
                {
                    "key": "ppRegression",
                    "test": "Phillips-Perron regression coefficient \u03c1",
                    "statistic": r["statistic"],
                    "lag": r["lag"],
                    "p": r["p"],
                    "null": "Non-stationary",
                    "smaller": r["smaller"],
                    "greater": r["greater"],
                }
            )
        except Exception:
            return {"error": "The PP regression coefficient test failed.", "note": prep["note"], "results": []}

    if run_pp_stud:
        try:
            r = pp_test(y, test_type="Z(t_alpha)")
            results.append(
                {
                    "key": "ppStudentized",
                    "test": "Phillips-Perron studentized \u03c4",
                    "statistic": r["statistic"],
                    "lag": r["lag"],
                    "p": r["p"],
                    "null": "Non-stationary",
                    "smaller": r["smaller"],
                    "greater": r["greater"],
                }
            )
        except Exception:
            return {"error": "The PP studentized test failed.", "note": prep["note"], "results": []}

    if run_kpss_level:
        try:
            r = kpss_test(y, null="Level")
            results.append(
                {
                    "key": "kpssLevel",
                    "test": "Kwiatkowski-Phillips-Schmidt-Shin Level \u03b7",
                    "statistic": r["statistic"],
                    "lag": r["lag"],
                    "p": r["p"],
                    "null": "Level stationary",
                    "smaller": r["smaller"],
                    "greater": r["greater"],
                }
            )
        except Exception:
            return {"error": "The KPSS test for level stationarity failed.", "note": prep["note"], "results": []}

    if run_kpss_trend:
        try:
            r = kpss_test(y, null="Trend")
            results.append(
                {
                    "key": "kpssTrend",
                    "test": "Kwiatkowski-Phillips-Schmidt-Shin Trend \u03b7",
                    "statistic": r["statistic"],
                    "lag": r["lag"],
                    "p": r["p"],
                    "null": "Trend stationary",
                    "smaller": r["smaller"],
                    "greater": r["greater"],
                }
            )
        except Exception:
            return {"error": "The KPSS test for trend stationarity failed.", "note": prep["note"], "results": []}

    return {"error": None, "note": prep["note"], "results": results}


# ── Main @jasp.analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("StationarityTimeSeries")
def stationarity_time_series(data: jasp.Dataset, opts: StationarityTimeSeriesOptions) -> jasp.Report:
    """Stationarity testing and time series transformations."""
    report = jasp.Report()

    any_test = bool(
        opts.adf_test
        or opts.pp_test_regression_coefficient
        or opts.pp_test_studentized
        or opts.kpss_level
        or opts.kpss_trend
    )

    test_cols = [
        jasp.TableColumn(key="test", label="Test", type="string"),
        jasp.TableColumn(key="statistic", label="Statistic", type="number"),
        jasp.TableColumn(key="lag", label="Truncation lag parameter", type="int"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
        jasp.TableColumn(key="null", label="H\u2080", type="string"),
    ]

    if not opts.dependent:
        if any_test:
            preview_defs = [
                (opts.adf_test, "Augmented Dickey-Fuller t", "Non-stationary"),
                (opts.pp_test_regression_coefficient, "Phillips-Perron regression coefficient \u03c1", "Non-stationary"),
                (opts.pp_test_studentized, "Phillips-Perron studentized \u03c4", "Non-stationary"),
                (opts.kpss_level, "Kwiatkowski-Phillips-Schmidt-Shin Level \u03b7", "Level stationary"),
                (opts.kpss_trend, "Kwiatkowski-Phillips-Schmidt-Shin Trend \u03b7", "Trend stationary"),
            ]
            report.table(
                "stationarity_tests",
                "Stationarity Tests",
                columns=test_cols,
                rows=[
                    {"test": nm, "statistic": None, "lag": None, "p": None, "null": h0}
                    for enabled, nm, h0 in preview_defs
                    if enabled
                ],
            )
        return report

    proj_cols = list(dict.fromkeys([c for c in (opts.dependent, opts.time) if c]))
    sub = data.select(proj_cols)
    dep_disp = data.display_name(opts.dependent)
    time_disp = data.display_name(opts.time) if opts.time else "t"
    dep_meta_obj = data.column_meta(opts.dependent)
    time_meta_obj = data.column_meta(opts.time) if opts.time else None
    dep_meta_dict = (
        column_meta_to_dict(dep_meta_obj)
        if (
            dep_meta_obj.semantic in ("currency", "percent", "unit", "fixed", "scientific")
            or dep_meta_obj.data_type in ("duration", "time")
        )
        else None
    )
    time_meta_dict = (
        column_meta_to_dict(time_meta_obj)
        if (time_meta_obj is not None and time_meta_obj.data_type in ("date", "datetime"))
        else None
    )

    prep = prepare_time_series_step(
        sub,
        opts.dependent,
        opts.time,
        opts.filter,
        opts.filter_by if opts.filter else "row",
        opts.row_start if (opts.filter and opts.filter_by == "row") else "",
        opts.row_end if (opts.filter and opts.filter_by == "row") else "",
        opts.time_start if (opts.filter and opts.filter_by == "time") else "",
        opts.time_end if (opts.filter and opts.filter_by == "time") else "",
        opts.date_start if (opts.filter and opts.filter_by == "date") else "",
        opts.date_end if (opts.filter and opts.filter_by == "date") else "",
    )

    for note in prep.get("notes") or []:
        report.callout(
            note["id"],
            note["text"],
            level=note.get("level", "info"),  # type: ignore[arg-type]
            title=note.get("title"),
        )

    if prep.get("error"):
        report.callout("stationarity_filter_error", prep["error"], level="error", title="Stationarity")
        return report

    if prep.get("empty"):
        report.callout("stationarity_empty", "No observations available.", level="warning", title="Stationarity")
        return report

    trans = transform_series_step(
        prep["y"],
        opts.log,
        opts.log_base if opts.log else "10",
        opts.root,
        opts.root_index if opts.root else "square",
        opts.box_cox,
        opts.box_cox_lambda_specification if opts.box_cox else "auto",
        opts.box_cox_lambda if (opts.box_cox and opts.box_cox_lambda_specification == "custom") else 0.0,
        opts.detrend,
        opts.polynomial_specification if opts.detrend else "auto",
        opts.polynomial_specification_auto_max if (opts.detrend and opts.polynomial_specification == "auto") else 5,
        opts.polynomial_specification_auto_ic if (opts.detrend and opts.polynomial_specification == "auto") else "aic",
        opts.detrend_poly if (opts.detrend and opts.polynomial_specification == "custom") else 1,
        opts.difference,
        opts.difference_lag if opts.difference else 1,
        opts.difference_order if opts.difference else 1,
    )

    if trans.get("error"):
        report.callout("stationarity_transform_error", trans["error"], level="error", title="Transformation")
        return report

    y_trans: list[float] = trans["y"]
    t_list: list[float] = prep["t"]
    is_date: bool = prep["is_date"]
    base_rids: list[int] = prep["base_rids"]

    # Position 1: Transformed Time Series Plot
    if opts.time_series_plot:
        ts_out = build_ts_plot_step(
            y_trans,
            t_list,
            base_rids,
            is_date,
            dep_disp,
            time_disp if opts.time and prep.get("time_valid") else "t",
            opts.time_series_plot_type,
            opts.time_series_plot_distribution,
            660,
            320,
            time_meta_dict,
            dep_meta_dict if not (opts.log or opts.root or opts.box_cox or opts.detrend or opts.difference) else None,
        )
        if "error" in ts_out:
            report.callout("stationarity_ts_plot_err", ts_out["error"], level="warning", title="Time Series Plot")
        else:
            report.plot(
                "stationarity_ts_plot",
                "Time Series Plot",
                ts_out["chart"],
                width=ts_out["width"],
                height=ts_out["height"],
            )

    # Position 2: Stationarity Tests Table
    if any_test:
        st_out = compute_stationarity_tests_step(
            y_trans,
            opts.test_na_action,
            opts.adf_test,
            opts.pp_test_regression_coefficient,
            opts.pp_test_studentized,
            opts.kpss_level,
            opts.kpss_trend,
        )
        if st_out.get("error"):
            report.callout("stationarity_test_error", st_out["error"], level="error", title="Stationarity Tests")
        else:
            res_list = st_out["results"]
            rows_out: list[dict[str, Any]] = []
            footnotes: list[jasp.Footnote] = []
            if st_out.get("note"):
                footnotes.append(jasp.Footnote(id="fn_na", text=st_out["note"]))

            smaller_targets: list[jasp.FootnoteTarget] = []
            greater_targets: list[jasp.FootnoteTarget] = []
            kpss_level_row_idx: int | None = None

            for idx, r in enumerate(res_list):
                rows_out.append(
                    {
                        "test": r["test"],
                        "statistic": r["statistic"],
                        "lag": r["lag"],
                        "p": r["p"],
                        "null": r["null"],
                    }
                )
                if r["smaller"]:
                    smaller_targets.append(jasp.FootnoteTarget(row=idx, col="p"))
                if r["greater"]:
                    greater_targets.append(jasp.FootnoteTarget(row=idx, col="p"))
                if r["key"] == "kpssLevel":
                    kpss_level_row_idx = idx

            if smaller_targets:
                footnotes.append(
                    jasp.Footnote(
                        id="fn_p_smaller",
                        text="The p-value is actually less than p-value shown (see Help file).",
                        targets=smaller_targets,
                    )
                )
            if greater_targets:
                footnotes.append(
                    jasp.Footnote(
                        id="fn_p_greater",
                        text="The p-value is actually greater than p-value shown (see Help file).",
                        targets=greater_targets,
                    )
                )

            degree = trans.get("chosen_poly_degree")
            if degree is not None:
                diffs = opts.difference_order if opts.difference else 0
                eff_deg = int(degree) - diffs
                if eff_deg >= 2:
                    msg = (
                        f"These p-values assume at most a linear trend. After removing a polynomial trend "
                        f"of degree {int(degree)} they are not valid."
                        if diffs == 0
                        else (
                            f"These p-values assume at most a linear trend. After removing a polynomial trend "
                            f"of degree {int(degree)}, which still has degree {eff_deg} after differencing, "
                            "they are not valid."
                        )
                    )
                    footnotes.append(
                        jasp.Footnote(
                            id="fn_poly_invalid",
                            text=msg,
                            targets=[jasp.FootnoteTarget(col="p")],
                        )
                    )
                elif eff_deg == 1 and kpss_level_row_idx is not None:
                    footnotes.append(
                        jasp.Footnote(
                            id="fn_kpss_detrend",
                            text=(
                                "The KPSS Level p-value assumes that only the mean was removed. The removed "
                                "polynomial trend still contains a linear trend fitted to the data (after any "
                                "differencing), so this p-value is too large and the test almost never rejects. "
                                "Use the KPSS Trend test instead."
                            ),
                            targets=[jasp.FootnoteTarget(row=kpss_level_row_idx, col="p")],
                        )
                    )

            report.table(
                "stationarity_tests",
                "Stationarity Tests",
                columns=test_cols,
                rows=rows_out,
                footnotes=footnotes or None,
            )

    # Position 3: ACF Plot
    if opts.acf:
        acf_out = build_acf_pacf_step(
            y_trans,
            "ACF",
            opts.acf_max_lag,
            opts.acf_zero_lag,
            opts.acf_ci,
            opts.acf_ci_level if opts.acf_ci else 0.95,
            opts.acf_ci_type if opts.acf_ci else "whiteNoise",
            opts.acf_na_action,
            480,
            320,
        )
        if "error" in acf_out:
            report.callout("stationarity_acf_err", acf_out["error"], level="warning", title="Autocorrelation Function")
        else:
            report.plot(
                "stationarity_acf_plot",
                "Autocorrelation Function",
                acf_out["chart"],
                caption=acf_out.get("note"),
                width=acf_out["width"],
                height=acf_out["height"],
            )
            if acf_out.get("note"):
                report.callout("stationarity_acf_note", acf_out["note"], level="info", title="ACF Missing Values")

    # Position 4: PACF Plot
    if opts.pacf:
        pacf_out = build_acf_pacf_step(
            y_trans,
            "PACF",
            opts.pacf_max_lag,
            False,
            opts.pacf_ci,
            opts.pacf_ci_level if opts.pacf_ci else 0.95,
            "whiteNoise",
            opts.pacf_na_action,
            480,
            320,
        )
        if "error" in pacf_out:
            report.callout(
                "stationarity_pacf_err", pacf_out["error"], level="warning", title="Partial Autocorrelation Function"
            )
        else:
            report.plot(
                "stationarity_pacf_plot",
                "Partial Autocorrelation Function",
                pacf_out["chart"],
                caption=pacf_out.get("note"),
                width=pacf_out["width"],
                height=pacf_out["height"],
            )
            if pacf_out.get("note"):
                report.callout("stationarity_pacf_note", pacf_out["note"], level="info", title="PACF Missing Values")

    # Position 5: Polynomial Detrending Table (auto mode)
    if opts.detrend and opts.polynomial_specification == "auto" and trans.get("poly_rows"):
        best_deg = trans.get("chosen_poly_degree")
        report.table(
            "stationarity_poly_table",
            "Detrend using linear regression",
            columns=[
                jasp.TableColumn(key="degree", label="Degree", type="int"),
                jasp.TableColumn(key="aic", label="AIC", type="number"),
                jasp.TableColumn(key="bic", label="BIC", type="number"),
            ],
            rows=trans["poly_rows"],
            footnotes=[
                jasp.Footnote(
                    id="fn_poly_deg",
                    text=f"A polynomial regression with a degree of {best_deg} was fitted.",
                )
            ],
        )

    # Save transformed column to dataset (exact row-ID alignment, even when sorted or filtered!)
    if opts.transformation_saved_to_data and opts.transformation_column.strip():
        col_vals = [None if (v is None or not math.isfinite(v)) else float(v) for v in y_trans]
        report.output_column(
            "transformed",
            name=opts.transformation_column.strip(),
            values=col_vals,
            row_ids=base_rids,
            column_type="scale",
            description=f"Transformed {dep_disp}",
        )

    return report
