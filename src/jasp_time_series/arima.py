"""Classical ARIMA / SARIMAX (`ARIMATimeSeries`) for `jaspTimeSeriesNeo`.

Pure-Python / NumPy / SciPy + Rust `jaspbayes_rs.bsts_kalman_filter` implementation providing:
- Exact Gaussian State-Space MLE (Gardner–Harvey–Phillips representation) with Jones/Monahan
  stationarity & invertibility reparameterization, CSS initialization, and exact profiled GLS
  for intercept, drift, and exogenous covariates (`xreg`).
- Unbiased residual variance, log-likelihood, AIC, AICc, BIC, numerical Hessian standard errors,
  t-statistics, p-values, and 95% confidence intervals matching `forecast::Arima`.
- Stepwise Hyndman–Khandakar automatic order selection (`auto.arima`) and spectral `findfrequency`.
- Residual diagnostics (Time Series Plot, ACF, Ljung-Box p-values, Q-Q plot), `output_column`
  for saved residuals, multi-step Kalman forecasting with 80%/95% intervals, and `output_dataset`
  for live forecast tables.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator
from scipy import linalg as sp_linalg
from scipy import optimize as sp_opt
from scipy import signal as sp_signal
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg
from jasp_bayes import import_jaspbayes

jb = import_jaspbayes("ARIMA")

from ._common import (
    build_acf_pacf_step,
    build_ts_plot_step,
    complete_series,
    compute_sample_acf,
    prepare_time_series_step,
)
from .stationarity import kpss_test


# ── Options Model (1:1 parity with ARIMATimeSeries.qml) ──────────────────────


class ARIMATimeSeriesOptions(jasp.OptionsModel):
    dependent: jasp.QmlVar = ""
    time: jasp.QmlVar = ""
    covariates: jasp.QmlVars = Field(default_factory=list)

    # Filtering
    filter: jasp.QmlBool = False
    filter_by: Literal["row", "time", "date"] = "row"
    row_start: Any = 1
    row_end: Any = 100
    time_start: Any = 1.0
    time_end: Any = 100.0
    date_start: jasp.QmlStr = ""
    date_end: jasp.QmlStr = ""

    # Model
    intercept: jasp.QmlBool = True
    seasonal: jasp.QmlBool = False
    period_specification: Literal["custom", "dominant"] = "custom"
    m: jasp.QmlInt = Field(default=12, ge=1)
    model_specification: Literal["auto", "custom"] = "auto"
    model_specification_auto_ic: Literal["aicc", "aic", "bic"] = "aicc"
    p: jasp.QmlInt = Field(default=0, ge=0)
    d: jasp.QmlInt = Field(default=0, ge=0)
    q: jasp.QmlInt = Field(default=0, ge=0)
    P: jasp.QmlInt = Field(default=0, ge=0, alias="P")
    D: jasp.QmlInt = Field(default=0, ge=0, alias="D")
    Q: jasp.QmlInt = Field(default=0, ge=0, alias="Q")

    # Observed time series plot
    time_series_plot: jasp.QmlBool = True
    time_series_plot_type: Literal["points", "line", "both"] = "both"
    time_series_plot_distribution: Literal["density", "histogram", "none"] = "none"

    # Residual diagnostics
    residual_time_series: jasp.QmlBool = False
    residual_time_series_type: Literal["points", "line", "both"] = "both"
    residual_time_series_distribution: Literal["density", "histogram", "none"] = "none"
    residual_qq: jasp.QmlBool = Field(default=False, alias="residualQQ")
    residual_acf: jasp.QmlBool = False
    residual_acf_na_action: Literal["listwise", "longest"] = "listwise"
    residual_acf_zero_lag: jasp.QmlBool = False
    residual_acf_ci: jasp.QmlBool = True
    residual_acf_ci_level: jasp.QmlCI = Field(default=0.95, gt=0.0, lt=1.0)
    residual_ljung_box: jasp.QmlBool = False
    residual_ljung_box_na_action: Literal["listwise", "longest"] = "listwise"
    ljung_box_significance_level: jasp.QmlFloat = Field(default=0.05, gt=0.0, lt=1.0)
    residual_max_lag: jasp.QmlInt = Field(default=10, ge=1)
    residual_saved_to_data: jasp.QmlBool = False
    residual_column: jasp.QmlStr = ""

    # Forecasting
    forecast_length: jasp.QmlInt = Field(default=0, ge=0)
    forecast_save_to_dataset: jasp.QmlBool = False
    forecast_save: jasp.QmlStr = ""
    forecast_time_series: jasp.QmlBool = False
    forecast_time_series_type: Literal["points", "line", "both"] = "both"
    forecast_time_series_observed: jasp.QmlBool = True
    forecast_table: jasp.QmlBool = False

    @field_validator("ljung_box_significance_level", mode="before")
    @classmethod
    def _v_alpha(cls, v: Any) -> float:
        f = jasp.qml.coerce_float(v, default=0.05)
        if not math.isfinite(f) or f <= 0.0:
            return 0.05
        if 1.0 <= f < 100.0:
            f = f / 100.0
        return f if 0.0 < f < 1.0 else 0.05


# ── Jones (1980) / Monahan (1984) Stationarity & Invertibility Bijection ─────


def _pacf_to_ar(pacf: np.ndarray) -> np.ndarray:
    """Map partial autocorrelations `r in (-1, 1)^k` to stationary AR coefficients `phi`."""
    k = len(pacf)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    if k == 1:
        return np.array([float(pacf[0])], dtype=np.float64)
    if k == 2:
        r0, r1 = float(pacf[0]), float(pacf[1])
        return np.array([r0 * (1.0 - r1), r1], dtype=np.float64)
    if k == 3:
        r0, r1, r2 = float(pacf[0]), float(pacf[1]), float(pacf[2])
        a0 = r0 * (1.0 - r1)
        return np.array([a0 - r2 * r1, r1 - r2 * a0, r2], dtype=np.float64)
    a = np.zeros(k, dtype=np.float64)
    a[0] = pacf[0]
    for j in range(1, k):
        rj = pacf[j]
        prev = a[:j].copy()
        for i in range(j):
            a[i] = prev[i] - rj * prev[j - 1 - i]
        a[j] = rj
    return a


def _ar_to_pacf(phi: np.ndarray) -> np.ndarray | None:
    """Inverse Levinson-Durbin map from AR coefficients to PACF; returns `None` if nonstationary."""
    k = len(phi)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    a = np.asarray(phi, dtype=np.float64).copy()
    pacf = np.zeros(k, dtype=np.float64)
    for j in range(k - 1, -1, -1):
        rj = float(a[j])
        if not math.isfinite(rj) or abs(rj) >= 1.0 - 1e-10:
            return None
        pacf[j] = rj
        if j > 0:
            denom = 1.0 - rj * rj
            prev = a[:j].copy()
            for i in range(j):
                a[i] = (prev[i] + rj * prev[j - 1 - i]) / denom
    return pacf


def _unconstrained_to_ar(u: np.ndarray, *, cap: float = 0.9999) -> np.ndarray:
    if len(u) == 0:
        return np.zeros(0, dtype=np.float64)
    r = cap * np.tanh(np.clip(u, -10.0, 10.0))
    return _pacf_to_ar(r)


def _ar_to_unconstrained(phi: np.ndarray, *, cap: float = 0.9999) -> np.ndarray:
    if len(phi) == 0:
        return np.zeros(0, dtype=np.float64)
    r = _ar_to_pacf(phi)
    if r is None:
        return np.zeros(len(phi), dtype=np.float64)
    r_clipped = np.clip(r / cap, -0.999999, 0.999999)
    return np.arctanh(r_clipped)


def _unconstrained_to_ma(u: np.ndarray) -> np.ndarray:
    # R convention: e_t + theta_1 e_{t-1} + ... -> invertible iff -theta is stationary
    return -_unconstrained_to_ar(u, cap=0.99999)


def _ma_to_unconstrained(theta: np.ndarray) -> np.ndarray:
    return _ar_to_unconstrained(-np.asarray(theta, dtype=np.float64), cap=0.99999)


# ── Polynomial Expansion & Differencing Operators ────────────────────────────


def _expand_arma_polys(
    ar: np.ndarray,
    ma: np.ndarray,
    sar: np.ndarray,
    sma: np.ndarray,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand seasonal × nonseasonal AR and MA polynomials (R `stats::arima` sign convention).

    Returns `(phi_tot, theta_tot)` where:
    - `(1 - sum phi_tot[k-1] B^k) = (1 - sum ar B^i)(1 - sum sar B^{j*m})`
    - `(1 + sum theta_tot[k-1] B^k) = (1 + sum ma B^i)(1 + sum sma B^{j*m})`
    """
    p, q, P, Q = len(ar), len(ma), len(sar), len(sma)
    if P == 0 and Q == 0:
        return ar, ma
    p_eff = p + P * m
    q_eff = q + Q * m

    ar_poly = np.zeros(p + 1, dtype=np.float64)
    ar_poly[0] = 1.0
    if p > 0:
        ar_poly[1:] = -ar
    sar_poly = np.zeros(P * m + 1, dtype=np.float64)
    sar_poly[0] = 1.0
    for j in range(P):
        sar_poly[(j + 1) * m] = -sar[j]
    full_ar = np.convolve(ar_poly, sar_poly)
    phi_tot = -full_ar[1 : p_eff + 1] if p_eff > 0 else np.zeros(0, dtype=np.float64)

    ma_poly = np.zeros(q + 1, dtype=np.float64)
    ma_poly[0] = 1.0
    if q > 0:
        ma_poly[1:] = ma
    sma_poly = np.zeros(Q * m + 1, dtype=np.float64)
    sma_poly[0] = 1.0
    for j in range(Q):
        sma_poly[(j + 1) * m] = sma[j]
    full_ma = np.convolve(ma_poly, sma_poly)
    theta_tot = full_ma[1 : q_eff + 1] if q_eff > 0 else np.zeros(0, dtype=np.float64)

    return phi_tot, theta_tot


def _diff_poly_coeffs(d: int, D: int, m: int) -> np.ndarray:
    """Return `delta = [delta_1, ..., delta_{d + D*m}]` such that `Delta(B) = 1 - sum delta_j B^j`."""
    poly = np.array([1.0], dtype=np.float64)
    for _ in range(d):
        poly = np.convolve(poly, np.array([1.0, -1.0], dtype=np.float64))
    if D > 0 and m >= 1:
        seas_diff = np.zeros(m + 1, dtype=np.float64)
        seas_diff[0] = 1.0
        seas_diff[m] = -1.0
        for _ in range(D):
            poly = np.convolve(poly, seas_diff)
    return -poly[1:]


def _apply_differencing(arr: np.ndarray, d: int, D: int, m: int) -> np.ndarray:
    """Apply `d` nonseasonal and `D` lag-`m` seasonal differences along axis 0."""
    out = arr
    for _ in range(d):
        out = out[1:] - out[:-1]
    for _ in range(D):
        out = out[m:] - out[:-m]
    return out


# ── Exact Gardner-Harvey-Phillips (GHP) Kalman Filter ────────────────────────


def _build_stationary_ghp(
    phi: np.ndarray, theta: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Build stationary unit-variance GHP state-space `(r, T, R, P0)` for ARMA(phi, theta)."""
    p_eff = len(phi)
    q_eff = len(theta)
    r = max(1, p_eff, q_eff + 1)

    T = np.zeros((r, r), dtype=np.float64)
    if p_eff > 0:
        T[:p_eff, 0] = phi
    if r > 1:
        T[:-1, 1:] = np.eye(r - 1, dtype=np.float64)

    R = np.zeros(r, dtype=np.float64)
    R[0] = 1.0
    if q_eff > 0:
        R[1 : q_eff + 1] = theta
    RQR = np.outer(R, R)

    if r == 1:
        a00 = float(T[0, 0])
        denom = max(1e-12, 1.0 - a00 * a00)
        P0 = np.array([[1.0 / denom]], dtype=np.float64)
    elif r == 2:
        p0 = float(phi[0]) if p_eff > 0 else 0.0
        p1 = float(phi[1]) if p_eff > 1 else 0.0
        t0 = float(theta[0]) if q_eff > 0 else 0.0
        om1 = 1.0 - p1
        denom = (1.0 + p1) * (om1 * om1 - p0 * p0)
        if abs(om1) > 1e-12 and denom > 1e-12:
            v00 = (om1 * (1.0 + t0 * t0) + 2.0 * p0 * t0) / denom
            v01 = (p0 * p1 * v00 + t0) / om1
            v11 = p1 * p1 * v00 + t0 * t0
            if math.isfinite(v00) and math.isfinite(v01) and math.isfinite(v11) and v00 > 0.0 and max(abs(v00), abs(v01), abs(v11)) <= 1e12:
                P0 = np.array([[v00, v01], [v01, v11]], dtype=np.float64)
            else:
                P0 = np.eye(2, dtype=np.float64) * 10.0
        else:
            P0 = np.eye(2, dtype=np.float64) * 10.0
    elif r <= 10:
        try:
            r2 = r * r
            kron_mat = -(T[:, None, :, None] * T[None, :, None, :]).reshape(r2, r2)
            kron_mat.flat[:: r2 + 1] += 1.0
            P0 = np.linalg.solve(kron_mat, RQR.ravel()).reshape(r, r)
            P0 = 0.5 * (P0 + P0.T)
            if (
                not math.isfinite(float(P0.sum()))
                or float(P0[0, 0]) <= 0.0
                or float(np.abs(P0).max()) > 1e12
            ):
                P0 = np.eye(r, dtype=np.float64) * 10.0
        except Exception:
            P0 = np.eye(r, dtype=np.float64) * 10.0
    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", sp_linalg.LinAlgWarning)
                P0 = sp_linalg.solve_discrete_lyapunov(T, RQR)
            P0 = 0.5 * (P0 + P0.T)
            if (
                not math.isfinite(float(P0.sum()))
                or float(P0[0, 0]) <= 0.0
                or float(np.abs(P0).max()) > 1e12
            ):
                P0 = np.eye(r, dtype=np.float64) * 10.0
        except Exception:
            P0 = np.eye(r, dtype=np.float64) * 10.0
    return r, T, R, P0


def _ghp_companion_filter_series(
    series_list: list[np.ndarray],
    phi: np.ndarray,
    theta: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Exact $O(n r^2)$ GHP Kalman filter for complete data, filtering multiple series simultaneously.

    Because the GHP filter gains depend only on `(phi, theta)` and NOT on the data, filtering `w`
    and all columns of `X_diff` together gives exact standardized innovations `v_t / sqrt(f_t)` for
    exact profiled GLS regression estimation.

    Once the Riccati covariance `P` converges to steady state (`steady == True`), the companion
    state recursion `v_t = y_t - a_{t,0}`, `a_{t+1} = T a_t + K v_t` is algebraically identical
    to a Direct Form II Transposed IIR filter `b = [1, -phi_0, ..., -phi_{r-1}]`,
    `a = [1, K_0 - phi_0, ..., K_{r-1} - phi_{r-1}]` with initial state `zi = -a_t`, executed in
    one C call via `scipy.signal.lfilter`.
    """
    n = len(series_list[0])
    n_ser = len(series_list)
    p_eff = len(phi)
    q_eff = len(theta)

    # White noise fast path (p_eff == 0 and q_eff == 0)
    if p_eff == 0 and q_eff == 0:
        return ([s.copy() for s in series_list], np.ones(n, dtype=np.float64))

    r, _T, R, P = _build_stationary_ghp(phi, theta)
    phi_pad = np.zeros(r, dtype=np.float64)
    if p_eff > 0:
        phi_pad[:p_eff] = phi
    phi_col = phi_pad[:, None]
    phi_row = phi_pad[None, :]
    RQR = np.outer(R, R)

    # Pre-allocate Riccati work buffers (avoids per-step np.outer heap allocations)
    g = np.empty(r, dtype=np.float64)
    K = np.zeros(r, dtype=np.float64)
    P_upd = np.empty((r, r), dtype=np.float64)
    TP = np.empty((r, r), dtype=np.float64)
    P_next = np.empty((r, r), dtype=np.float64)
    P_diff = np.empty((r, r), dtype=np.float64)
    F = np.empty(n, dtype=np.float64)
    rm1 = r - 1
    steady_start = r + 4

    if n_ser == 1:
        y_1d = np.asarray(series_list[0], dtype=np.float64)
        V_1d = np.empty(n, dtype=np.float64)
        a = np.zeros(r, dtype=np.float64)
        a_next = np.empty(r, dtype=np.float64)
        tmp_a = np.empty(r, dtype=np.float64)

        for t in range(n):
            a0 = float(a[0])
            v_t = float(y_1d[t]) - a0
            V_1d[t] = v_t
            p00 = float(P[0, 0])
            if not math.isfinite(p00) or p00 <= 1e-12 or p00 > 1e12:
                return ([np.full(n, np.nan, dtype=np.float64)], np.full(n, np.nan, dtype=np.float64))
            F[t] = p00

            p_col0 = P[:, 0]
            np.multiply(p_col0, 1.0 / p00, out=g)
            g0 = float(g[0])
            if r > 1:
                np.multiply(phi_pad[:-1], g0, out=K[:-1])
                K[:-1] += g[1:]
            K[rm1] = phi_pad[rm1] * g0

            # P_upd = P - outer(p_col0, g)
            np.multiply(p_col0[:, None], g[None, :], out=P_upd)
            np.subtract(P, P_upd, out=P_upd)
            # TP = T @ P_upd
            np.multiply(phi_col, P_upd[0:1, :], out=TP)
            if r > 1:
                TP[:-1] += P_upd[1:]
            # P_next = TP @ T.T + RQR
            np.multiply(TP[:, 0:1], phi_row, out=P_next)
            if r > 1:
                P_next[:, :-1] += TP[:, 1:]
            P_next += RQR
            # Safe non-aliased symmetrization using P_upd as scratch
            np.add(P_next, P_next.T, out=P_upd)
            np.multiply(P_upd, 0.5, out=P_next)

            # State prediction: a_next = T @ a + K * v_t
            np.multiply(phi_pad, a0, out=a_next)
            np.multiply(K, v_t, out=tmp_a)
            a_next += tmp_a
            if r > 1:
                a_next[:-1] += a[1:]
            a, a_next = a_next, a

            if t >= steady_start and abs(p00 - 1.0) < 1e-11:
                np.subtract(P_next, P, out=P_diff)
                if float(np.abs(P_diff).max()) < 1e-11:
                    p_next00 = float(P_next[0, 0])
                    if math.isfinite(p_next00) and p_next00 > 1e-12:
                        if t + 1 < n:
                            F[t + 1 :] = p_next00
                            b_iir = np.empty(r + 1, dtype=np.float64)
                            b_iir[0] = 1.0
                            b_iir[1:] = -phi_pad
                            a_iir = np.empty(r + 1, dtype=np.float64)
                            a_iir[0] = 1.0
                            np.subtract(K, phi_pad, out=a_iir[1:])
                            v_tail, zf = sp_signal.lfilter(b_iir, a_iir, y_1d[t + 1 :], zi=-a)
                            if not math.isfinite(float(v_tail.sum())) or not math.isfinite(float(zf.sum())):
                                return ([np.full(n, np.nan, dtype=np.float64)], np.full(n, np.nan, dtype=np.float64))
                            V_1d[t + 1 :] = v_tail
                        break
            P, P_next = P_next, P

        if not math.isfinite(float(V_1d.sum())) or not math.isfinite(float(P.sum())) or float(np.abs(P).max()) > 1e12:
            return ([np.full(n, np.nan, dtype=np.float64)], np.full(n, np.nan, dtype=np.float64))
        return ([V_1d], F)

    # Multi-series path (w + X_diff columns simultaneously)
    Y = np.column_stack(series_list)
    V = np.empty((n, n_ser), dtype=np.float64)
    A = np.zeros((r, n_ser), dtype=np.float64)
    A_next = np.empty((r, n_ser), dtype=np.float64)
    tmp_A = np.empty((r, n_ser), dtype=np.float64)
    v_t_buf = np.empty(n_ser, dtype=np.float64)

    for t in range(n):
        np.subtract(Y[t], A[0], out=v_t_buf)
        V[t] = v_t_buf
        p00 = float(P[0, 0])
        if not math.isfinite(p00) or p00 <= 1e-12 or p00 > 1e12:
            return ([np.full(n, np.nan, dtype=np.float64) for _ in range(n_ser)], np.full(n, np.nan, dtype=np.float64))
        F[t] = p00

        p_col0 = P[:, 0]
        np.multiply(p_col0, 1.0 / p00, out=g)
        g0 = float(g[0])
        if r > 1:
            np.multiply(phi_pad[:-1], g0, out=K[:-1])
            K[:-1] += g[1:]
        K[rm1] = phi_pad[rm1] * g0

        np.multiply(p_col0[:, None], g[None, :], out=P_upd)
        np.subtract(P, P_upd, out=P_upd)
        np.multiply(phi_col, P_upd[0:1, :], out=TP)
        if r > 1:
            TP[:-1] += P_upd[1:]
        np.multiply(TP[:, 0:1], phi_row, out=P_next)
        if r > 1:
            P_next[:, :-1] += TP[:, 1:]
        P_next += RQR
        np.add(P_next, P_next.T, out=P_upd)
        np.multiply(P_upd, 0.5, out=P_next)

        np.multiply(phi_col, A[0:1, :], out=A_next)
        np.multiply(K[:, None], v_t_buf[None, :], out=tmp_A)
        A_next += tmp_A
        if r > 1:
            A_next[:-1] += A[1:]
        A, A_next = A_next, A

        if t >= steady_start and abs(p00 - 1.0) < 1e-11:
            np.subtract(P_next, P, out=P_diff)
            if float(np.abs(P_diff).max()) < 1e-11:
                p_next00 = float(P_next[0, 0])
                if math.isfinite(p_next00) and p_next00 > 1e-12:
                    if t + 1 < n:
                        F[t + 1 :] = p_next00
                        b_iir = np.empty(r + 1, dtype=np.float64)
                        b_iir[0] = 1.0
                        b_iir[1:] = -phi_pad
                        a_iir = np.empty(r + 1, dtype=np.float64)
                        a_iir[0] = 1.0
                        np.subtract(K, phi_pad, out=a_iir[1:])
                        v_tail, zf = sp_signal.lfilter(b_iir, a_iir, Y[t + 1 :], axis=0, zi=-A)
                        if not math.isfinite(float(v_tail.sum())) or not math.isfinite(float(zf.sum())):
                            return ([np.full(n, np.nan, dtype=np.float64) for _ in range(n_ser)], np.full(n, np.nan, dtype=np.float64))
                        V[t + 1 :] = v_tail
                    break
        P, P_next = P_next, P

    if not math.isfinite(float(V.sum())) or not math.isfinite(float(P.sum())) or float(np.abs(P).max()) > 1e12:
        return ([np.full(n, np.nan, dtype=np.float64) for _ in range(n_ser)], np.full(n, np.nan, dtype=np.float64))
    return ([V[:, j] for j in range(n_ser)], F)


def _build_augmented_ghp_ssm(
    phi: np.ndarray,
    theta: np.ndarray,
    d: int,
    D: int,
    m: int,
    sigma2: float = 1.0,
    kappa: float = 1e6,
) -> tuple[int, list[float], list[float], list[float], list[float], list[float]]:
    """Build full augmented GHP SSM matrices for `jaspbayes_rs.bsts_kalman_filter` (handles NAs & forecasting)."""
    r, T_arma, R_arma, P0_arma = _build_stationary_ghp(phi, theta)
    if d == 0 and D == 0:
        z_vec = [0.0] * r
        z_vec[0] = 1.0
        a0 = [0.0] * r
        rqr = np.outer(R_arma, R_arma)
        if sigma2 != 1.0:
            rqr = sigma2 * rqr
            p0_arr = sigma2 * P0_arma
        else:
            p0_arr = P0_arma
        return (
            r,
            a0,
            p0_arr.ravel().tolist(),
            z_vec,
            T_arma.ravel().tolist(),
            rqr.ravel().tolist(),
        )

    delta = _diff_poly_coeffs(d, D, m)
    nd = len(delta)
    dim = r + nd

    Z = np.zeros(dim, dtype=np.float64)
    Z[0] = 1.0
    Z[r:] = delta

    T = np.zeros((dim, dim), dtype=np.float64)
    T[:r, :r] = T_arma
    T[r, :] = Z
    if nd > 1:
        T[r + 1 :, r : dim - 1] = np.eye(nd - 1, dtype=np.float64)

    RQR = np.zeros((dim, dim), dtype=np.float64)
    RQR[:r, :r] = sigma2 * np.outer(R_arma, R_arma)

    P0 = np.zeros((dim, dim), dtype=np.float64)
    P0[:r, :r] = sigma2 * P0_arma
    P0[r:, r:] = sigma2 * kappa * np.eye(nd, dtype=np.float64)

    a0 = [0.0] * dim
    return (
        dim,
        a0,
        P0.ravel().tolist(),
        Z.tolist(),
        T.ravel().tolist(),
        RQR.ravel().tolist(),
    )


def _eval_loglik_and_beta(
    y: np.ndarray,
    X: np.ndarray | None,
    ar: np.ndarray,
    ma: np.ndarray,
    sar: np.ndarray,
    sma: np.ndarray,
    d: int,
    D: int,
    m: int,
    *,
    has_missing: bool,
    w_diff: np.ndarray | None = None,
    X_diff: np.ndarray | None = None,
    beta_fixed: np.ndarray | None = None,
    _obs_mask: np.ndarray | None = None,
    _y_opt: list[float | None] | None = None,
    _x_opts: list[list[float | None]] | None = None,
) -> dict[str, Any]:
    """Evaluate exact Gaussian ARIMA log-likelihood (profiling out `sigma2` and optionally `beta`)."""
    phi, theta = _expand_arma_polys(ar, ma, sar, sma, m)
    nd = d + D * m

    if not has_missing:
        assert w_diff is not None
        nstar = len(w_diff)
        if beta_fixed is not None and X_diff is not None and X_diff.shape[1] > 0:
            resid_w = w_diff - X_diff @ beta_fixed
            v_list, F = _ghp_companion_filter_series([resid_w], phi, theta)
            if not math.isfinite(float(F.sum())) or float(F.min()) <= 0.0:
                return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": beta_fixed.copy(), "innov": np.full(nstar, np.nan), "F": F, "nstar": nstar}
            v = v_list[0]
            beta_hat = beta_fixed.copy()
        elif X_diff is not None and X_diff.shape[1] > 0:
            k_reg = X_diff.shape[1]
            series_in = [w_diff] + [X_diff[:, j] for j in range(k_reg)]
            v_list, F = _ghp_companion_filter_series(series_in, phi, theta)
            if not math.isfinite(float(F.sum())) or float(F.min()) <= 0.0:
                return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": np.zeros(k_reg, dtype=np.float64), "innov": np.full(nstar, np.nan), "F": F, "nstar": nstar}
            inv_sf = 1.0 / np.sqrt(F)
            yw = v_list[0] * inv_sf
            if k_reg == 1:
                xw0 = v_list[1] * inv_sf
                if not math.isfinite(float(yw.sum())) or not math.isfinite(float(xw0.sum())):
                    return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": np.zeros(1, dtype=np.float64), "innov": np.full(nstar, np.nan), "F": F, "nstar": nstar}
                denom = float(np.dot(xw0, xw0))
                b0 = float(np.dot(xw0, yw)) / denom if denom > 0.0 else 0.0
                beta_hat = np.array([b0], dtype=np.float64)
                v = v_list[0] - b0 * v_list[1]
            else:
                Xw = np.column_stack([v_list[j + 1] * inv_sf for j in range(k_reg)])
                if not math.isfinite(float(yw.sum())) or not math.isfinite(float(Xw.sum())):
                    return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": np.zeros(k_reg, dtype=np.float64), "innov": np.full(nstar, np.nan), "F": F, "nstar": nstar}
                beta_hat, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
                v = v_list[0] - sum(float(beta_hat[j]) * v_list[j + 1] for j in range(k_reg))
        else:
            v_list, F = _ghp_companion_filter_series([w_diff], phi, theta)
            if not math.isfinite(float(F.sum())) or float(F.min()) <= 0.0:
                return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": np.zeros(0, dtype=np.float64), "innov": np.full(nstar, np.nan), "F": F, "nstar": nstar}
            v = v_list[0]
            beta_hat = np.zeros(0, dtype=np.float64)

        e = v / np.sqrt(F)
        if not math.isfinite(float(e.sum())):
            return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": beta_hat, "innov": np.full(nstar, np.nan), "F": F, "nstar": nstar}
        ss = float(np.dot(e, e))
        if not math.isfinite(ss) or ss < 0.0:
            return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": beta_hat, "innov": np.full(nstar, np.nan), "F": F, "nstar": nstar}
        sigma2_ml = max(1e-18, ss / float(nstar))
        sum_log_f = float(np.sum(np.log(F)))
        ll = -0.5 * (float(nstar) * (math.log(2.0 * math.pi) + 1.0 + math.log(sigma2_ml)) + sum_log_f)
        if not math.isfinite(ll):
            ll = -math.inf
        return {
            "loglik": ll,
            "sigma2_ml": sigma2_ml,
            "beta": beta_hat,
            "innov": e,
            "F": F,
            "nstar": nstar,
        }

    # Missing-value path: exact augmented GHP Kalman filter in Rust (`jaspbayes_rs.bsts_kalman_filter`)
    dim, a0, p0_flat, z_vec, t_flat, rqr_flat = _build_augmented_ghp_ssm(phi, theta, d, D, m, sigma2=1.0)
    obs_mask = _obs_mask if _obs_mask is not None else np.isfinite(y)
    obs_mask_list = None if (_y_opt is not None and (_x_opts is not None or X is None)) else obs_mask.tolist()

    if X is not None and X.shape[1] > 0:
        k_reg = X.shape[1]
        if beta_fixed is not None:
            beta_hat = beta_fixed.copy()
            y_adj = y - X @ beta_hat
            oml = obs_mask.tolist() if obs_mask_list is None else obs_mask_list
            y_adj_opt = [None if not ok else float(val) for val, ok in zip(y_adj.tolist(), oml)]
            kf = jb.bsts_kalman_filter(y_adj_opt, dim, 0.0, a0, p0_flat, z_vec, t_flat, rqr_flat)
            v_all = np.asarray(kf["one_step_errors"], dtype=np.float64)
            F_all = np.asarray(kf["innovation_variances"], dtype=np.float64)
        else:
            # Linear Kalman GLS on observed rows (filter y and each X column with same missing mask);
            # linearity of the Kalman filter gives v_all = vy_all - sum_j beta_j * vx_j without a 3rd call.
            y_opt = _y_opt if _y_opt is not None else [None if not ok else float(val) for val, ok in zip(y.tolist(), obs_mask_list)]
            kf_y = jb.bsts_kalman_filter(y_opt, dim, 0.0, a0, p0_flat, z_vec, t_flat, rqr_flat)
            F_all = np.asarray(kf_y["innovation_variances"], dtype=np.float64)
            vy_all = np.asarray(kf_y["one_step_errors"], dtype=np.float64)
            vx_cols = []
            for j in range(k_reg):
                xj_opt = _x_opts[j] if _x_opts is not None else [None if not ok else float(val) for val, ok in zip(X[:, j].tolist(), obs_mask_list)]
                kf_x = jb.bsts_kalman_filter(xj_opt, dim, 0.0, a0, p0_flat, z_vec, t_flat, rqr_flat)
                vx_cols.append(np.asarray(kf_x["one_step_errors"], dtype=np.float64))
            use_gls = obs_mask.copy()
            if nd > 0:
                use_gls[:nd] = False
            use_gls &= np.isfinite(F_all) & (F_all > 1e-14)
            inv_sf = 1.0 / np.sqrt(F_all[use_gls])
            yw = vy_all[use_gls] * inv_sf
            if k_reg == 1:
                xw0 = vx_cols[0][use_gls] * inv_sf
                denom = float(np.dot(xw0, xw0))
                b0 = float(np.dot(xw0, yw)) / denom if denom > 0.0 else 0.0
                beta_hat = np.array([b0], dtype=np.float64)
                v_all = vy_all - b0 * vx_cols[0]
            else:
                Xw = np.column_stack([vx[use_gls] * inv_sf for vx in vx_cols])
                beta_hat, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
                v_all = vy_all - sum(float(beta_hat[j]) * vx_cols[j] for j in range(k_reg))
    else:
        beta_hat = np.zeros(0, dtype=np.float64)
        y_opt = _y_opt if _y_opt is not None else [None if not ok else float(val) for val, ok in zip(y.tolist(), obs_mask_list)]
        kf = jb.bsts_kalman_filter(y_opt, dim, 0.0, a0, p0_flat, z_vec, t_flat, rqr_flat)
        v_all = np.asarray(kf["one_step_errors"], dtype=np.float64)
        F_all = np.asarray(kf["innovation_variances"], dtype=np.float64)

    use = obs_mask.copy()
    use[:nd] = False
    use &= np.isfinite(F_all) & (F_all > 1e-14)
    nstar = int(np.sum(use))
    if nstar < 1:
        return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": beta_hat, "innov": np.full(len(y), np.nan), "F": F_all, "nstar": 0}

    e_use = v_all[use] / np.sqrt(F_all[use])
    if not bool(np.all(np.isfinite(e_use))):
        return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": beta_hat, "innov": np.full(len(y), np.nan), "F": F_all, "nstar": nstar}
    ss = float(np.dot(e_use, e_use))
    if not math.isfinite(ss) or ss < 0.0:
        return {"loglik": -math.inf, "sigma2_ml": math.nan, "beta": beta_hat, "innov": np.full(len(y), np.nan), "F": F_all, "nstar": nstar}
    sigma2_ml = max(1e-18, ss / float(nstar))
    sum_log_f = float(np.sum(np.log(F_all[use])))
    ll = -0.5 * (float(nstar) * (math.log(2.0 * math.pi) + 1.0 + math.log(sigma2_ml)) + sum_log_f)
    if not math.isfinite(ll):
        ll = -math.inf

    full_resid = np.full(len(y), np.nan, dtype=np.float64)
    ok_all = obs_mask & np.isfinite(F_all) & (F_all > 1e-14)
    full_resid[ok_all] = v_all[ok_all] / np.sqrt(F_all[ok_all])
    return {
        "loglik": ll,
        "sigma2_ml": sigma2_ml,
        "beta": beta_hat,
        "innov": full_resid,
        "F": F_all,
        "nstar": nstar,
    }


# ── Exact CSS Initialization & SARIMAX MLE Fitting ───────────────────────────


def _css_objective(
    u: np.ndarray,
    w: np.ndarray,
    X_diff: np.ndarray | None,
    p: int,
    q: int,
    P: int,
    Q: int,
    m: int,
) -> float:
    ar = _unconstrained_to_ar(u[:p])
    ma = _unconstrained_to_ma(u[p : p + q])
    sar = _unconstrained_to_ar(u[p + q : p + q + P])
    sma = _unconstrained_to_ma(u[p + q + P : p + q + P + Q])
    phi, theta = _expand_arma_polys(ar, ma, sar, sma, m)

    # Profile beta by OLS on w_diff for CSS initialization
    if X_diff is not None and X_diff.shape[1] > 0:
        beta, *_ = np.linalg.lstsq(X_diff, w, rcond=None)
        z = w - X_diff @ beta
    else:
        z = w

    n = len(z)
    p_eff = len(phi)
    q_eff = len(theta)
    start = p_eff
    # Exact CSS recursion: e[t] = z[t] - sum_{i=1}^{p} phi_i z[t-i] - sum_{j=1}^{q} theta_j e[t-j]
    # for t >= start (with e[0:start] = 0), evaluated via C `scipy.signal.lfilter`
    if p_eff > 0:
        ar_b = np.empty(p_eff + 1, dtype=np.float64)
        ar_b[0] = 1.0
        ar_b[1:] = -phi
        rhs = sp_signal.lfilter(ar_b, [1.0], z)[start:]
    else:
        rhs = z[start:]
    if q_eff > 0:
        ma_a = np.empty(q_eff + 1, dtype=np.float64)
        ma_a[0] = 1.0
        ma_a[1:] = theta
        e_tail = sp_signal.lfilter([1.0], ma_a, rhs)
    else:
        e_tail = rhs
    n_eff = max(1, n - start)
    ss = float(np.dot(e_tail, e_tail))
    if not math.isfinite(ss) or ss <= 0.0:
        return 1e12
    return 0.5 * math.log(ss / float(n_eff))


# ── ARMA Characteristic Root Guards (matching `forecast:::myarima`) ──────────

_AUTO_ARIMA_MIN_ROOT = 1.0 + 1e-2  # exact `forecast:::myarima` near-unit-root threshold
_POLY_ZERO_TOL = 1e-8  # exact `forecast:::myarima` trailing-zero cutoff


def _poly_min_root(coeffs: np.ndarray, *, negate: bool) -> float:
    """Return minimum root modulus of `1 - sum c_k z^k = 0` (`negate=True`) or `1 + sum c_k z^k = 0`."""
    if len(coeffs) == 0:
        return math.inf
    if not bool(np.all(np.isfinite(coeffs))):
        return 0.0
    nz = np.flatnonzero(np.abs(coeffs) > _POLY_ZERO_TOL)
    if len(nz) == 0:
        return math.inf
    trimmed = coeffs[: int(nz[-1]) + 1]
    # Solve the reciprocal monic polynomial `w^k + a_1 w^{k-1} + ... + a_k = 0` (`w = 1/z`).
    # Monic form avoids dividing by a tiny trailing coefficient while matching R `polyroot`.
    poly_monic = np.empty(len(trimmed) + 1, dtype=np.float64)
    poly_monic[0] = 1.0
    poly_monic[1:] = -trimmed if negate else trimmed
    try:
        inv_roots = np.roots(poly_monic)
    except Exception:
        return 0.0
    if len(inv_roots) == 0 or not bool(np.all(np.isfinite(inv_roots))):
        return 0.0
    max_inv = float(np.max(np.abs(inv_roots)))
    if not math.isfinite(max_inv):
        return 0.0
    if max_inv <= 0.0:
        return math.inf
    return 1.0 / max_inv


def _arma_min_root(
    ar: np.ndarray,
    ma: np.ndarray,
    sar: np.ndarray,
    sma: np.ndarray,
    m: int,
) -> float:
    """Compute minimum AR/MA/SAR/SMA characteristic root modulus matching `forecast:::myarima`.

    The roots of the expanded `(1 - ar(z))(1 - sar(z^m))` and `(1 + ma(z))(1 + sma(z^m))`
    polynomials are the union of the nonseasonal roots and the `m`-th roots of the seasonal
    factors, matching `min(abs(polyroot(c(1, -phi))), abs(polyroot(c(1, theta))))`.
    """
    minroot = 2.0
    if len(ar) > 0:
        minroot = min(minroot, _poly_min_root(ar, negate=True))
    if len(sar) > 0 and m >= 1:
        r_sar = _poly_min_root(sar, negate=True)
        minroot = min(minroot, r_sar ** (1.0 / float(m)) if math.isfinite(r_sar) else math.inf)
    if len(ma) > 0:
        minroot = min(minroot, _poly_min_root(ma, negate=False))
    if len(sma) > 0 and m >= 1:
        r_sma = _poly_min_root(sma, negate=False)
        minroot = min(minroot, r_sma ** (1.0 / float(m)) if math.isfinite(r_sma) else math.inf)
    return minroot


def _is_valid_auto_arima_fit(
    fit: dict[str, Any],
    ic: Literal["aicc", "aic", "bic"],
    *,
    min_root_threshold: float = _AUTO_ARIMA_MIN_ROOT,
) -> bool:
    """Acceptance guard matching `forecast:::myarima` (`minroot < 1 + 1e-2 || checkarima(fit)`)."""
    if not math.isfinite(float(fit.get(ic, math.inf))):
        return False
    if float(fit.get("min_root", 0.0)) < min_root_threshold:
        return False
    if not bool(fit.get("hessian_ok", False)):
        return False
    coef = fit.get("coef", [])
    se = fit.get("se", [])
    if len(se) != len(coef):
        return False
    if not all(math.isfinite(float(c)) for c in coef):
        return False
    if not all(math.isfinite(float(s)) and float(s) > 0.0 for s in se):
        return False
    return True


def fit_sarimax(
    y_in: np.ndarray,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 1),
    *,
    xreg: np.ndarray | None = None,
    xreg_names: Sequence[str] = (),
    include_constant: bool = True,
    compute_hessian: bool = True,
    _min_root_for_hessian: float | None = None,
    _max_ic_for_hessian: tuple[str, float] | None = None,
) -> dict[str, Any]:
    """Fit exact Gaussian MLE SARIMAX(p, d, q)(P, D, Q)[m] matching `forecast::Arima`."""
    p, d, q = order
    P, D, Q, m = seasonal_order
    if m < 2:
        P = D = Q = 0
        m = 1

    y = np.asarray(y_in, dtype=np.float64).copy()
    n_total = len(y)
    nd = d + D * m
    if n_total <= nd + 1:
        raise ValueError("Not enough observations to fit the ARIMA model.")

    # Trim leading/trailing NAs for nobs accounting (matching forecast::Arima),
    # while keeping full series length for drift index & residuals alignment.
    obs_idx = np.flatnonzero(np.isfinite(y))
    if len(obs_idx) == 0:
        raise ValueError("Dependent variable contains no finite observations.")
    first_obs = int(obs_idx[0])
    last_obs = int(obs_idx[-1])
    y_work = y[first_obs : last_obs + 1]
    n_work = len(y_work)
    n_nonmiss = int(np.sum(np.isfinite(y_work)))
    if n_nonmiss <= nd + 1:
        raise ValueError("Not enough non-missing observations to fit the ARIMA model.")

    # Build regression design matrix matching `forecast::Arima`
    include_mean = False
    include_drift = False
    if include_constant:
        if d + D == 0:
            include_mean = True
        elif d + D == 1:
            include_drift = True

    reg_cols: list[np.ndarray] = []
    reg_names: list[str] = []
    if include_mean:
        reg_cols.append(np.ones(n_work, dtype=np.float64))
        reg_names.append("intercept")
    if include_drift:
        reg_cols.append(np.arange(1, n_work + 1, dtype=np.float64))
        reg_names.append("drift")
    if xreg is not None and xreg.shape[1] > 0:
        x_slice = np.asarray(xreg, dtype=np.float64)[first_obs : last_obs + 1]
        if not bool(np.all(np.isfinite(x_slice))):
            raise ValueError("Covariates cannot contain missing or non-finite values.")
        for j in range(x_slice.shape[1]):
            reg_cols.append(x_slice[:, j])
            reg_names.append(str(xreg_names[j]) if j < len(xreg_names) else f"xreg{j + 1}")

    X_work = np.column_stack(reg_cols) if reg_cols else None
    k_reg = X_work.shape[1] if X_work is not None else 0
    has_missing = bool(np.any(~np.isfinite(y_work)))

    w_diff = _apply_differencing(y_work, d, D, m) if not has_missing else None
    X_diff = _apply_differencing(X_work, d, D, m) if (not has_missing and X_work is not None) else None
    # Precompute missing-value observation lists once outside BFGS & Hessian loops
    obs_mask_work = np.isfinite(y_work) if has_missing else None
    if has_missing and obs_mask_work is not None:
        oml = obs_mask_work.tolist()
        y_opt_work: list[float | None] | None = [
            None if not ok else float(val) for val, ok in zip(y_work.tolist(), oml)
        ]
        x_opts_work: list[list[float | None]] | None = (
            [
                [None if not ok else float(val) for val, ok in zip(X_work[:, j].tolist(), oml)]
                for j in range(k_reg)
            ]
            if (X_work is not None and k_reg > 0)
            else None
        )
    else:
        y_opt_work = None
        x_opts_work = None

    n_arma = p + q + P + Q

    # Optimize ARMA parameters (beta is profiled via exact Kalman GLS inside objective!)
    if n_arma == 0:
        ar = np.zeros(0, dtype=np.float64)
        ma = np.zeros(0, dtype=np.float64)
        sar = np.zeros(0, dtype=np.float64)
        sma = np.zeros(0, dtype=np.float64)
    else:
        u0 = np.zeros(n_arma, dtype=np.float64)
        u_bounds = [(-5.0, 5.0)] * n_arma
        # Fast CSS warm start on complete differenced series
        if not has_missing and w_diff is not None and len(w_diff) > (p + P * m + 4):
            try:
                res_css = sp_opt.minimize(
                    _css_objective,
                    u0,
                    args=(w_diff, X_diff, p, q, P, Q, m),
                    method="L-BFGS-B",
                    bounds=u_bounds,
                    options={"maxiter": 60, "ftol": 1e-10, "gtol": 1e-4},
                )
                if math.isfinite(float(res_css.fun)) and bool(np.all(np.isfinite(res_css.x))):
                    u0 = np.clip(res_css.x, -4.0, 4.0)
            except Exception:
                pass

        def _neg_ll_u(u_vec: np.ndarray) -> float:
            ar_c = _unconstrained_to_ar(u_vec[:p])
            ma_c = _unconstrained_to_ma(u_vec[p : p + q])
            sar_c = _unconstrained_to_ar(u_vec[p + q : p + q + P])
            sma_c = _unconstrained_to_ma(u_vec[p + q + P : p + q + P + Q])
            ev = _eval_loglik_and_beta(
                y_work, X_work, ar_c, ma_c, sar_c, sma_c, d, D, m,
                has_missing=has_missing, w_diff=w_diff, X_diff=X_diff,
                _obs_mask=obs_mask_work, _y_opt=y_opt_work, _x_opts=x_opts_work,
            )
            ll = ev["loglik"]
            return -ll if math.isfinite(ll) else 1e12

        best_u = u0.copy()
        best_val = _neg_ll_u(best_u)
        need_zero_fallback = not has_missing
        try:
            res_ml = sp_opt.minimize(
                _neg_ll_u,
                u0,
                method="L-BFGS-B",
                bounds=u_bounds,
                options={"maxiter": 120, "ftol": 1e-12, "gtol": 1e-6},
            )
            if float(res_ml.fun) < best_val and bool(np.all(np.isfinite(res_ml.x))):
                best_val = float(res_ml.fun)
                best_u = res_ml.x.copy()
                if res_ml.success:
                    r_chk = _arma_min_root(
                        _unconstrained_to_ar(best_u[:p]),
                        _unconstrained_to_ma(best_u[p : p + q]),
                        _unconstrained_to_ar(best_u[p + q : p + q + P]),
                        _unconstrained_to_ma(best_u[p + q + P : p + q + P + Q]),
                        m,
                    )
                    if r_chk >= _AUTO_ARIMA_MIN_ROOT:
                        need_zero_fallback = False
        except Exception:
            pass

        if need_zero_fallback and not bool(np.allclose(u0, 0.0)):
            try:
                res_ml2 = sp_opt.minimize(
                    _neg_ll_u,
                    np.zeros(n_arma, dtype=np.float64),
                    method="L-BFGS-B",
                    bounds=u_bounds,
                    options={"maxiter": 120, "ftol": 1e-12, "gtol": 1e-6},
                )
                if float(res_ml2.fun) < best_val and bool(np.all(np.isfinite(res_ml2.x))):
                    best_val = float(res_ml2.fun)
                    best_u = res_ml2.x.copy()
            except Exception:
                pass

        ar = _unconstrained_to_ar(best_u[:p])
        ma = _unconstrained_to_ma(best_u[p : p + q])
        sar = _unconstrained_to_ar(best_u[p + q : p + q + P])
        sma = _unconstrained_to_ma(best_u[p + q + P : p + q + P + Q])

    ev_final = _eval_loglik_and_beta(
        y_work, X_work, ar, ma, sar, sma, d, D, m,
        has_missing=has_missing, w_diff=w_diff, X_diff=X_diff,
        _obs_mask=obs_mask_work, _y_opt=y_opt_work, _x_opts=x_opts_work,
    )
    ll = float(ev_final["loglik"])
    if not math.isfinite(ll):
        raise ValueError("ARIMA log-likelihood is not finite.")
    beta_hat = np.asarray(ev_final["beta"], dtype=np.float64)
    nstar = int(ev_final["nstar"])

    # Full-length residuals matching R `stats::arima` (length == n_total)
    phi_tot, theta_tot = _expand_arma_polys(ar, ma, sar, sma, m)
    if not has_missing and nd == 0:
        work_resid = np.asarray(ev_final["innov"], dtype=np.float64)
    elif not has_missing:
        # Run exact augmented Kalman filter once at MLE so first `nd` residuals match stats::arima
        dim, a0, p0_flat, z_vec, t_flat, rqr_flat = _build_augmented_ghp_ssm(phi_tot, theta_tot, d, D, m, sigma2=1.0)
        y_adj = y_work - (X_work @ beta_hat if (X_work is not None and k_reg > 0) else 0.0)
        kf = jb.bsts_kalman_filter(y_adj.tolist(), dim, 0.0, a0, p0_flat, z_vec, t_flat, rqr_flat)
        v_all = np.asarray(kf["one_step_errors"], dtype=np.float64)
        F_all = np.asarray(kf["innovation_variances"], dtype=np.float64)
        work_resid = v_all / np.sqrt(np.maximum(1e-14, F_all))
    else:
        work_resid = np.asarray(ev_final["innov"], dtype=np.float64)

    full_resid = np.full(n_total, np.nan, dtype=np.float64)
    full_resid[first_obs : last_obs + 1] = work_resid

    # Assemble parameter vector & names in R `stats::arima` order
    coef_parts = [ar, ma, sar, sma, beta_hat]
    coef = np.concatenate([c for c in coef_parts if len(c) > 0]) if (n_arma + k_reg) > 0 else np.zeros(0, dtype=np.float64)
    coef_names = (
        [f"ar{i}" for i in range(1, p + 1)]
        + [f"ma{i}" for i in range(1, q + 1)]
        + [f"sar{i}" for i in range(1, P + 1)]
        + [f"sma{i}" for i in range(1, Q + 1)]
        + list(reg_names)
    )

    n_coef = len(coef)
    npar = n_coef + 1  # + 1 for sigma^2
    aic = -2.0 * ll + 2.0 * float(npar)
    aicc = (
        aic + 2.0 * float(npar) * (float(nstar) / float(nstar - npar - 1) - 1.0)
        if nstar > npar + 1
        else math.inf
    )
    bic = aic + float(npar) * (math.log(float(nstar)) - 2.0)

    # Unbiased residual variance matching `forecast::Arima`: sum(res^2) / (nstar - n_coef)
    ss_resid = float(np.nansum(work_resid * work_resid))
    denom_unbiased = max(1, nstar - n_coef)
    sigma2_unbiased = ss_resid / float(denom_unbiased)

    min_root = _arma_min_root(ar, ma, sar, sma, m)

    # Numerical Hessian covariance matrix of `(ar, ma, sar, sma, beta)` at MLE (exact R stats::arima)
    se = np.full(n_coef, math.nan, dtype=np.float64)
    hessian_ok = n_coef == 0
    ic_vals = {"aic": aic, "aicc": aicc, "bic": bic}
    ic_better = (
        _max_ic_for_hessian is None
        or ic_vals[_max_ic_for_hessian[0]] < _max_ic_for_hessian[1]
    )
    should_compute_hessian = (
        compute_hessian
        and n_coef > 0
        and ic_better
        and (_min_root_for_hessian is None or min_root >= _min_root_for_hessian)
    )
    if should_compute_hessian:
        def _neg_ll_full(theta_vec: np.ndarray) -> float:
            ar_c = theta_vec[:p]
            ma_c = theta_vec[p : p + q]
            sar_c = theta_vec[p + q : p + q + P]
            sma_c = theta_vec[p + q + P : p + q + P + Q]
            beta_c = theta_vec[n_arma:]
            # Guard stationarity/invertibility when stepping near boundary
            if (p > 0 and _ar_to_pacf(ar_c) is None) or (q > 0 and _ar_to_pacf(-ma_c) is None):
                return math.nan
            if (P > 0 and _ar_to_pacf(sar_c) is None) or (Q > 0 and _ar_to_pacf(-sma_c) is None):
                return math.nan
            ev = _eval_loglik_and_beta(
                y_work, X_work, ar_c, ma_c, sar_c, sma_c, d, D, m,
                has_missing=has_missing, w_diff=w_diff, X_diff=X_diff,
                beta_fixed=beta_c,
                _obs_mask=obs_mask_work, _y_opt=y_opt_work, _x_opts=x_opts_work,
            )
            return -float(ev["loglik"])

        f0 = _neg_ll_full(coef)
        H = np.zeros((n_coef, n_coef), dtype=np.float64)
        steps = np.array([max(1e-4, 1e-4 * abs(float(c))) for c in coef], dtype=np.float64)
        diag_ok = math.isfinite(f0)
        off_diag_ok = True
        for i in range(n_coef):
            hi = steps[i]
            found_i = False
            # Shrink step if near stationarity/invertibility boundary
            for _ in range(6):
                ep = coef.copy()
                em = coef.copy()
                ep[i] += hi
                em[i] -= hi
                fp = _neg_ll_full(ep)
                fm = _neg_ll_full(em)
                if math.isfinite(fp) and math.isfinite(fm):
                    H[i, i] = (fp - 2.0 * f0 + fm) / (hi * hi)
                    steps[i] = hi
                    found_i = True
                    break
                hi *= 0.25
            if not found_i:
                diag_ok = False
        for i in range(n_coef):
            for j in range(i + 1, n_coef):
                hi, hj = steps[i], steps[j]
                found_ij = False
                for _ in range(4):
                    epp = coef.copy(); epp[i] += hi; epp[j] += hj
                    epm = coef.copy(); epm[i] += hi; epm[j] -= hj
                    emp = coef.copy(); emp[i] -= hi; emp[j] += hj
                    emm = coef.copy(); emm[i] -= hi; emm[j] -= hj
                    fpp, fpm, fmp, fmm = _neg_ll_full(epp), _neg_ll_full(epm), _neg_ll_full(emp), _neg_ll_full(emm)
                    if all(math.isfinite(v) for v in (fpp, fpm, fmp, fmm)):
                        hij = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj)
                        H[i, j] = H[j, i] = hij
                        found_ij = True
                        break
                    hi *= 0.25
                    hj *= 0.25
                if not found_ij:
                    off_diag_ok = False
        try:
            H = 0.5 * (H + H.T)
            cov = np.linalg.inv(H)
            diag_c = np.diag(cov)
            se = np.where(np.isfinite(diag_c) & (diag_c > 0.0), np.sqrt(np.maximum(0.0, diag_c)), math.nan)
            if (
                diag_ok
                and off_diag_ok
                and bool(np.all(np.isfinite(H)))
                and bool(np.all(np.diag(H) > 0.0))
                and bool(np.all(np.isfinite(se)))
                and bool(np.all(se > 0.0))
            ):
                # Scale-invariant positive-definiteness check on unit-diagonal normalized Hessian
                inv_sd = 1.0 / np.sqrt(np.diag(H))
                H_norm = H * np.outer(inv_sd, inv_sd)
                min_eig = float(np.min(np.linalg.eigvalsh(H_norm)))
                hessian_ok = math.isfinite(min_eig) and min_eig > 1e-12
        except np.linalg.LinAlgError:
            try:
                cov = np.linalg.pinv(H)
                diag_c = np.diag(cov)
                se = np.where(np.isfinite(diag_c) & (diag_c > 0.0), np.sqrt(np.maximum(0.0, diag_c)), math.nan)
            except Exception:
                pass

    return {
        "order": (p, d, q),
        "seasonal_order": (P, D, Q, m),
        "arma": [p, q, P, Q, m, d, D],
        "ar": ar.tolist(),
        "ma": ma.tolist(),
        "sar": sar.tolist(),
        "sma": sma.tolist(),
        "beta": beta_hat.tolist(),
        "reg_names": reg_names,
        "include_mean": include_mean,
        "include_drift": include_drift,
        "coef_names": coef_names,
        "coef": coef.tolist(),
        "se": se.tolist(),
        "min_root": float(min_root),
        "hessian_ok": bool(hessian_ok),
        "sigma2": float(sigma2_unbiased),
        "sigma2_ml": float(ev_final["sigma2_ml"]),
        "loglik": ll,
        "aic": float(aic),
        "aicc": float(aicc),
        "bic": float(bic),
        "nobs": int(nstar),
        "first_obs": first_obs,
        "last_obs": last_obs,
        "n_work": n_work,
        "n_total": n_total,
        "residuals": [math.nan if not math.isfinite(v) else float(v) for v in full_resid.tolist()],
    }


# ── Exact Multi-Step Kalman Forecasting (via Rust `bsts_kalman_filter`) ──────


def forecast_sarimax(
    fit: dict[str, Any],
    y_orig: np.ndarray,
    h: int,
    *,
    xreg_train: np.ndarray | None = None,
    xreg_future: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact `h`-step-ahead ARIMA forecasts & 80%/95% prediction intervals."""
    p, d, q = fit["order"]
    P, D, Q, m = fit["seasonal_order"]
    ar = np.asarray(fit["ar"], dtype=np.float64)
    ma = np.asarray(fit["ma"], dtype=np.float64)
    sar = np.asarray(fit["sar"], dtype=np.float64)
    sma = np.asarray(fit["sma"], dtype=np.float64)
    beta = np.asarray(fit["beta"], dtype=np.float64)
    sigma2 = float(fit["sigma2"])
    first_obs = int(fit["first_obs"])
    last_obs = int(fit["last_obs"])

    y_work = np.asarray(y_orig, dtype=np.float64)[first_obs : last_obs + 1]
    n_work = len(y_work)

    # Build aligned training & future regression matrices
    train_cols: list[np.ndarray] = []
    fut_cols: list[np.ndarray] = []
    if fit["include_mean"]:
        train_cols.append(np.ones(n_work, dtype=np.float64))
        fut_cols.append(np.ones(h, dtype=np.float64))
    if fit["include_drift"]:
        # Match forecast::forecast.forecast_ARIMA: drift continues from n_work + 1 .. n_work + h
        # (Wait: if there were trailing NAs in y_orig after last_obs, original length is len(y_orig),
        #  drift in forecast::Arima uses length(y) of trimmed series + 1:h.)
        train_cols.append(np.arange(1, n_work + 1, dtype=np.float64))
        fut_cols.append(np.arange(n_work + 1, n_work + h + 1, dtype=np.float64))
    if xreg_train is not None and xreg_train.shape[1] > 0:
        x_tr = np.asarray(xreg_train, dtype=np.float64)[first_obs : last_obs + 1]
        if xreg_future is None or xreg_future.shape[0] < h or xreg_future.shape[1] != x_tr.shape[1]:
            raise ValueError("Future covariate values are required for forecasting.")
        x_fu = np.asarray(xreg_future, dtype=np.float64)[:h]
        for j in range(x_tr.shape[1]):
            train_cols.append(x_tr[:, j])
            fut_cols.append(x_fu[:, j])

    if train_cols and len(beta) > 0:
        X_tr = np.column_stack(train_cols)
        X_fu = np.column_stack(fut_cols)
        y_adj = y_work - X_tr @ beta
        fut_reg = X_fu @ beta
    else:
        y_adj = y_work
        fut_reg = np.zeros(h, dtype=np.float64)

    phi_tot, theta_tot = _expand_arma_polys(ar, ma, sar, sma, m)
    dim, a0, p0_flat, z_vec, t_flat, rqr_flat = _build_augmented_ghp_ssm(
        phi_tot, theta_tot, d, D, m, sigma2=sigma2
    )
    y_ext: list[float | None] = [None if not math.isfinite(v) else float(v) for v in y_adj.tolist()] + [None] * h
    kf = jb.bsts_kalman_filter(y_ext, dim, 0.0, a0, p0_flat, z_vec, t_flat, rqr_flat)
    pred_state = np.asarray(kf["predicted_means"], dtype=np.float64).reshape(n_work + h, dim)
    F_ext = np.asarray(kf["innovation_variances"], dtype=np.float64)
    z_arr = np.asarray(z_vec, dtype=np.float64)

    fc_mean = pred_state[n_work:] @ z_arr + fut_reg
    fc_se = np.sqrt(np.maximum(0.0, F_ext[n_work:]))

    z80 = float(sp_stats.norm.ppf(0.90))
    z95 = float(sp_stats.norm.ppf(0.975))
    return {
        "mean": fc_mean.tolist(),
        "se": fc_se.tolist(),
        "lower80": (fc_mean - z80 * fc_se).tolist(),
        "upper80": (fc_mean + z80 * fc_se).tolist(),
        "lower95": (fc_mean - z95 * fc_se).tolist(),
        "upper95": (fc_mean + z95 * fc_se).tolist(),
    }


# ── Spectral Dominant Frequency & Hyndman-Khandakar `auto.arima` ─────────────


def find_dominant_frequency(y_in: np.ndarray) -> int:
    """Port of `forecast::findfrequency(y)` using AR(p) AIC spectrum on longest contiguous segment."""
    prep = complete_series(np.asarray(y_in, dtype=np.float64), missing_values="longest")
    if prep["error"] is not None:
        return 1
    y = prep["y"]
    n = len(y)
    if n < 6:
        return 1
    # Linear detrend
    t = np.arange(1, n + 1, dtype=np.float64)
    X = np.column_stack([np.ones(n), t])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    x = y - X @ beta
    x = x - float(np.mean(x))
    var_x = float(np.dot(x, x)) / float(n)
    if var_x <= 0.0:
        return 1

    # Yule-Walker AR(k) order selection by AIC (matching stats::ar.yw)
    max_ord = min(n - 1, int(math.floor(10.0 * math.log10(float(n)))))
    _, r_all = compute_sample_acf(x, max(1, max_ord))
    best_aic = float(n) * math.log(var_x)
    best_phi = np.zeros(0, dtype=np.float64)
    best_var = var_x

    phi_prev = np.zeros(max_ord, dtype=np.float64)
    r = r_all[1:]
    v_k = var_x
    for k in range(1, min(max_ord, len(r)) + 1):
        if k == 1:
            pk = r[0]
            phi_k = np.array([pk], dtype=np.float64)
        else:
            num = r[k - 1] - float(np.dot(phi_prev[: k - 1], r[k - 2 :: -1]))
            den = 1.0 - float(np.dot(phi_prev[: k - 1], r[: k - 1]))
            if abs(den) < 1e-12:
                break
            pk = num / den
            if abs(pk) >= 0.999:
                break
            phi_k = np.empty(k, dtype=np.float64)
            phi_k[: k - 1] = phi_prev[: k - 1] - pk * phi_prev[k - 2 :: -1]
            phi_k[k - 1] = pk
        v_k = v_k * max(1e-12, 1.0 - pk * pk)
        phi_prev[:k] = phi_k
        aic_k = float(n) * math.log(max(1e-15, v_k)) + 2.0 * float(k)
        if aic_k < best_aic:
            best_aic = aic_k
            best_phi = phi_k.copy()
            best_var = v_k

    # AR spectral density on 500 frequencies [0, 0.5]
    n_freq = 500
    freqs = np.linspace(0.0, 0.5, n_freq)
    if len(best_phi) == 0:
        spec = np.full(n_freq, best_var, dtype=np.float64)
    else:
        ks = np.arange(1, len(best_phi) + 1, dtype=np.float64)
        # 1 - sum phi_k exp(-2*pi*i*f*k)
        denom = 1.0 - np.exp(-2j * math.pi * np.outer(freqs, ks)) @ best_phi
        spec = best_var / np.maximum(1e-15, np.abs(denom) ** 2)

    if float(np.max(spec)) <= 10.0:
        return 1
    peak_idx = int(np.argmax(spec))
    f_peak = float(freqs[peak_idx])
    if f_peak <= 0.0:
        up = np.flatnonzero(np.diff(spec) > 0.0)
        if len(up) == 0:
            return 1
        start = int(up[0]) + 1
        next_max = start + int(np.argmax(spec[start:]))
        if next_max >= n_freq - 1 or freqs[next_max] <= 0.0:
            return 1
        return max(1, int(math.floor(1.0 / float(freqs[next_max]) + 0.5)))
    return max(1, int(math.floor(1.0 / f_peak + 0.5)))


def _choose_nsdiffs(y: np.ndarray, m: int) -> int:
    """Choose seasonal differencing `D in {0, 1}` using seasonal strength `F_S > 0.64` (matching `forecast::nsdiffs`)."""
    if m < 2:
        return 0
    fin = y[np.isfinite(y)]
    n = len(fin)
    if n < 2 * m + 2:
        return 0
    # Centered moving average trend + seasonal means (classical additive decomposition)
    kernel = np.ones(m, dtype=np.float64) / float(m)
    if m % 2 == 0:
        k2 = np.convolve(kernel, np.array([0.5, 0.5]))
        trend = np.convolve(fin, k2, mode="valid")
        offset = m // 2
    else:
        trend = np.convolve(fin, kernel, mode="valid")
        offset = (m - 1) // 2
    detr = fin[offset : offset + len(trend)] - trend
    idx = np.arange(offset, offset + len(trend)) % m
    seas = np.zeros_like(detr)
    for s in range(m):
        mask = idx == s
        if np.any(mask):
            seas[mask] = float(np.mean(detr[mask]))
    seas -= float(np.mean(seas))
    rem = detr - seas
    var_sr = float(np.var(seas + rem, ddof=1))
    var_r = float(np.var(rem, ddof=1))
    if var_sr <= 0.0:
        return 0
    strength = max(0.0, 1.0 - var_r / var_sr)
    return 1 if strength > 0.64 else 0


def _choose_ndiffs(y: np.ndarray, max_d: int = 2) -> int:
    """Choose nonseasonal differencing `d in {0, 1, 2}` via KPSS Level test (`p < 0.05`, matching `forecast::ndiffs`)."""
    x = y[np.isfinite(y)]
    d = 0
    while d < max_d and len(x) >= 6:
        try:
            res = kpss_test(x, null="Level")
            if float(res["p"]) >= 0.05:
                break
        except Exception:
            break
        x = np.diff(x)
        d += 1
    return d


def auto_fit_sarimax(
    y_in: np.ndarray,
    *,
    seasonal: bool = False,
    m: int = 1,
    xreg: np.ndarray | None = None,
    xreg_names: Sequence[str] = (),
    allow_constant: bool = True,
    ic: Literal["aicc", "aic", "bic"] = "aicc",
) -> dict[str, Any]:
    """Stepwise Hyndman–Khandakar (2008) automatic ARIMA selection matching `forecast::auto.arima`."""
    y = np.asarray(y_in, dtype=np.float64)
    obs_idx = np.flatnonzero(np.isfinite(y))
    if len(obs_idx) == 0:
        raise ValueError("All observations are missing.")
    n_obs = len(obs_idx)
    eff_m = m if (seasonal and m >= 2) else 1

    # Residualize xreg with OLS to determine d, D cleanly (exact forecast::auto.arima strategy)
    if xreg is not None and xreg.shape[1] > 0:
        valid = np.isfinite(y)
        X_aug = np.column_stack([np.ones(int(np.sum(valid))), xreg[valid]])
        b, *_ = np.linalg.lstsq(X_aug, y[valid], rcond=None)
        y_for_diff = y[valid] - X_aug @ b
    else:
        y_for_diff = y[np.isfinite(y)]

    D = _choose_nsdiffs(y_for_diff, eff_m) if eff_m >= 2 else 0
    y_after_D = y_for_diff[eff_m:] - y_for_diff[:-eff_m] if D == 1 else y_for_diff
    d = _choose_ndiffs(y_after_D, max_d=2)

    max_p = min(5, max(0, n_obs // 3))
    max_q = min(5, max(0, n_obs // 3))
    max_P = min(2, max(0, n_obs // (3 * eff_m))) if eff_m >= 2 else 0
    max_Q = min(2, max(0, n_obs // (3 * eff_m))) if eff_m >= 2 else 0
    if eff_m >= 2:
        if max_P > 0:
            max_p = min(max_p, eff_m - 1)
        if max_Q > 0:
            max_q = min(max_q, eff_m - 1)
    can_const = bool(allow_constant and (d + D) <= 1)

    visited: dict[tuple[int, int, int, int, bool], dict[str, Any] | None] = {}
    best_ic_ref = [math.inf]

    def _try_model(p_: int, q_: int, P_: int, Q_: int, c_: bool) -> dict[str, Any] | None:
        jasp.check_cancelled()
        if p_ < 0 or q_ < 0 or P_ < 0 or Q_ < 0:
            return None
        if p_ > max_p or q_ > max_q or P_ > max_P or Q_ > max_Q:
            return None
        if p_ + q_ + P_ + Q_ > 5:
            return None
        c_eff = bool(c_ and can_const)
        key = (p_, q_, P_, Q_, c_eff)
        if key in visited:
            return visited[key]
        try:
            fit = fit_sarimax(
                y,
                (p_, d, q_),
                (P_, D, Q_, eff_m),
                xreg=xreg,
                xreg_names=xreg_names,
                include_constant=c_eff,
                compute_hessian=True,
                _min_root_for_hessian=_AUTO_ARIMA_MIN_ROOT,
                _max_ic_for_hessian=(ic, best_ic_ref[0]),
            )
            if not _is_valid_auto_arima_fit(fit, ic):
                fit = None
        except Exception:
            fit = None
        visited[key] = fit
        if fit is not None and float(fit[ic]) < best_ic_ref[0]:
            best_ic_ref[0] = float(fit[ic])
        return fit

    # Canonical Hyndman–Khandakar initial candidate set
    if eff_m >= 2:
        init_specs = [
            (min(2, max_p), min(2, max_q), min(1, max_P), min(1, max_Q), can_const),
            (0, 0, 0, 0, can_const),
            (min(1, max_p), 0, min(1, max_P), 0, can_const),
            (0, min(1, max_q), 0, min(1, max_Q), can_const),
        ]
    else:
        init_specs = [
            (min(2, max_p), min(2, max_q), 0, 0, can_const),
            (0, 0, 0, 0, can_const),
            (min(1, max_p), 0, 0, 0, can_const),
            (0, min(1, max_q), 0, 0, can_const),
        ]
    if can_const:
        init_specs.append((0, 0, 0, 0, False))

    best_fit: dict[str, Any] | None = None
    best_key: tuple[int, int, int, int, bool] | None = None
    best_ic = math.inf

    for spec in init_specs:
        cand = _try_model(*spec)
        if cand is not None and float(cand[ic]) < best_ic:
            best_ic = float(cand[ic])
            best_fit = cand
            best_key = (spec[0], spec[1], spec[2], spec[3], bool(spec[4] and can_const))

    if best_fit is None or best_key is None:
        raise ValueError("The ARIMA model could not be fit.")

    # Stepwise local search (exact `forecast::auto.arima` neighbor order & first-improvement jump)
    max_models = 94
    while len(visited) < max_models:
        p0, q0, P0, Q0, c0 = best_key
        neighbors: list[tuple[int, int, int, int, bool]] = []
        if eff_m >= 2:
            neighbors.extend(
                [
                    (p0, q0, P0 - 1, Q0, c0),
                    (p0, q0, P0, Q0 - 1, c0),
                    (p0, q0, P0 + 1, Q0, c0),
                    (p0, q0, P0, Q0 + 1, c0),
                    (p0, q0, P0 - 1, Q0 - 1, c0),
                    (p0, q0, P0 - 1, Q0 + 1, c0),
                    (p0, q0, P0 + 1, Q0 - 1, c0),
                    (p0, q0, P0 + 1, Q0 + 1, c0),
                ]
            )
        neighbors.extend(
            [
                (p0 - 1, q0, P0, Q0, c0),
                (p0, q0 - 1, P0, Q0, c0),
                (p0 + 1, q0, P0, Q0, c0),
                (p0, q0 + 1, P0, Q0, c0),
                (p0 - 1, q0 - 1, P0, Q0, c0),
                (p0 - 1, q0 + 1, P0, Q0, c0),
                (p0 + 1, q0 - 1, P0, Q0, c0),
                (p0 + 1, q0 + 1, P0, Q0, c0),
            ]
        )
        if can_const:
            neighbors.append((p0, q0, P0, Q0, not c0))

        improved = False
        for nb in neighbors:
            if len(visited) >= max_models:
                break
            cand = _try_model(*nb)
            if cand is not None and float(cand[ic]) < best_ic - 1e-8:
                best_ic = float(cand[ic])
                best_fit = cand
                best_key = (nb[0], nb[1], nb[2], nb[3], bool(nb[4] and can_const))
                improved = True
                break
        if not improved:
            break

    # Winning candidate already has validated roots and exact numerical Hessian SEs
    return best_fit


# ── Cached @jasp.step Workers & Diagnostic / Forecast Plots ──────────────────


@jasp.step(cache="auto")
def fit_arima_step(
    y_list: list[float],
    cov_cols: list[list[float]],
    cov_display_names: list[str],
    model_spec: Literal["auto", "custom"],
    auto_ic: Literal["aicc", "aic", "bic"],
    intercept: bool,
    seasonal: bool,
    period_spec: Literal["custom", "dominant"],
    m_opt: int,
    p_opt: int,
    d_opt: int,
    q_opt: int,
    P_opt: int,
    D_opt: int,
    Q_opt: int,
) -> dict[str, Any]:
    """Fit manual or automatic SARIMAX model (cached independently of plot/forecast toggles)."""
    y = np.asarray(y_list, dtype=np.float64)
    seasonal_note: str | None = None
    eff_seasonal = False
    eff_m = 1

    if seasonal:
        if period_spec == "dominant":
            dom = find_dominant_frequency(y)
            if dom < 2:
                eff_seasonal = False
                eff_m = 1
                seasonal_note = (
                    "No dominant seasonal period was found in the data, so a nonseasonal model was fitted."
                )
            else:
                eff_seasonal = True
                eff_m = dom
                seasonal_note = f"Seasonal period: {dom} (dominant period)."
        else:
            if m_opt >= 2:
                eff_seasonal = True
                eff_m = m_opt
            else:
                if model_spec == "custom" and (P_opt + D_opt + Q_opt) > 0:
                    return {
                        "error": (
                            "The seasonal period must be at least 2 when a seasonal order (P, D or Q) is larger "
                            "than 0. With a period of 1, the seasonal terms repeat the nonseasonal lag-1 terms and "
                            "cannot be estimated or reported separately. Set the period to the number of observations "
                            "per cycle (e.g., 12 for monthly data with a yearly cycle), set the seasonal orders to 0, "
                            "or disable seasonal components."
                        )
                    }
                eff_seasonal = False
                eff_m = 1
                seasonal_note = (
                    "A seasonal period of 1 has no seasonal pattern, so a nonseasonal model was fitted."
                )

    xreg = np.column_stack([np.asarray(c, dtype=np.float64) for c in cov_cols]) if cov_cols else None

    try:
        if model_spec == "custom":
            P_u, D_u, Q_u = (P_opt, D_opt, Q_opt) if eff_seasonal else (0, 0, 0)
            fit = fit_sarimax(
                y,
                (p_opt, d_opt, q_opt),
                (P_u, D_u, Q_u, eff_m),
                xreg=xreg,
                xreg_names=cov_display_names,
                include_constant=intercept,
                compute_hessian=True,
            )
        else:
            fit = auto_fit_sarimax(
                y,
                seasonal=eff_seasonal,
                m=eff_m,
                xreg=xreg,
                xreg_names=cov_display_names,
                allow_constant=intercept,
                ic=auto_ic,
            )
    except jasp.CancelledError:
        raise
    except Exception:
        return {"error": "The ARIMA model could not be fit."}

    fit["error"] = None
    fit["seasonal_note"] = seasonal_note
    return fit


@jasp.step(cache="auto")
def compute_ljung_box_step(
    resid_list: list[float],
    max_lag: int,
    fitdf: int,
    na_action: Literal["listwise", "longest"],
    sig_level: float,
    width: int = 480,
    height: int = 320,
) -> dict[str, Any]:
    """Compute exact Ljung-Box test p-values & theme-free Vega-Lite v6 scatter plot."""
    prep = complete_series(np.asarray(resid_list, dtype=np.float64), missing_values=na_action)
    if prep["error"] is not None:
        return {"error": prep["error"], "note": None}

    y = prep["y"]
    n = len(y)
    if max_lag < 1 or max_lag >= n:
        return {
            "error": (
                f"The maximum lag must be positive and smaller than the number of selected observations ({n})."
            ),
            "note": None,
        }
    if max_lag <= fitdf:
        return {
            "error": (
                f"The Ljung-Box test needs a maximum lag larger than the number of estimated AR and MA "
                f"coefficients ({fitdf})."
            ),
            "note": None,
        }

    _, r_all = compute_sample_acf(y, max_lag)
    r = r_all[1:]
    tested_lags = list(range(fitdf + 1, max_lag + 1))
    p_vals: list[float] = []
    for h in tested_lags:
        ks = np.arange(1, h + 1, dtype=np.float64)
        q_stat = float(n) * float(n + 2) * float(np.sum((r[:h] ** 2) / (float(n) - ks)))
        pval = float(sp_stats.chi2.sf(q_stat, df=h - fitdf))
        if not math.isfinite(pval):
            return {"error": "The Ljung-Box test failed for the selected observations.", "note": None}
        p_vals.append(pval)

    note = prep["note"]
    if fitdf > 0:
        fitdf_note = (
            f"The p-values account for the {fitdf} estimated AR or MA coefficient (degrees of freedom: lag minus "
            f"{fitdf}), so lag {fitdf} has no test and is not shown."
            if fitdf == 1
            else (
                f"The p-values account for the {fitdf} estimated AR and MA coefficients (degrees of freedom: lag "
                f"minus {fitdf}), so lags up to {fitdf} have no test and are not shown."
            )
        )
        note = f"{note} {fitdf_note}" if note else fitdf_note

    df = pl.DataFrame({"lag": tested_lags, "p": p_vals})
    sig_df = pl.DataFrame({"y_sig": [float(sig_level)]})
    x_scale = alt.Scale(domain=[0.5, float(max_lag) + 0.5], zero=False)
    y_scale = alt.Scale(domain=[0.0, 1.0], zero=True)
    x_ticks = list(range(1, max_lag + 1))
    if len(x_ticks) > 15:
        step = max(1, int(math.ceil(len(x_ticks) / 10.0)))
        x_ticks = x_ticks[::step]

    rule = (
        alt.Chart(sig_df)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.4, opacity=0.65, clip=True)
        .encode(y=alt.Y("y_sig:Q", title="p-value", scale=y_scale))
    )
    pts = (
        alt.Chart(df)
        .mark_circle(size=56, opacity=0.9, clip=True)
        .encode(
            x=alt.X("lag:Q", title="Lag", scale=x_scale, axis=alt.Axis(values=x_ticks, format="d")),
            y=alt.Y("p:Q", title="p-value", scale=y_scale),
            tooltip=[
                alt.Tooltip("lag:Q", format="d", title="Lag"),
                alt.Tooltip("p:Q", format=".4f", title="p-value"),
            ],
        )
    )
    chart = alt.layer(rule, pts).properties(width=width, height=height)
    return {
        "error": None,
        "note": note,
        "lags": tested_lags,
        "p_values": p_vals,
        "chart": chart,
        "width": width,
        "height": height,
    }


@jasp.step(cache="auto")
def build_arima_forecast_step(
    fit: dict[str, Any],
    y_list: list[float],
    t_list: list[float],
    base_rids: list[int],
    has_time: bool,
    cov_train: list[list[float]],
    cov_future: list[list[float]] | None,
    horizon: int,
) -> dict[str, Any]:
    """Compute exact `h`-step-ahead ARIMA forecasts & intervals."""
    if horizon <= 0:
        return {"error": None, "empty": True}
    x_tr = np.column_stack([np.asarray(c, dtype=np.float64) for c in cov_train]) if cov_train else None
    x_fu = np.column_stack([np.asarray(c, dtype=np.float64) for c in cov_future]) if cov_future else None
    try:
        fc = forecast_sarimax(fit, np.asarray(y_list, dtype=np.float64), horizon, xreg_train=x_tr, xreg_future=x_fu)
    except Exception as exc:
        return {"error": f"Forecasting failed: {exc}"}

    steps_ahead = list(range(1, horizon + 1))
    if not has_time:
        t_end = float(t_list[-1]) if t_list else 0.0
        t_pred = [int(round(t_end)) + s for s in steps_ahead]
    else:
        t_pred = steps_ahead

    return {
        "error": None,
        "empty": False,
        "t": t_pred,
        "mean": fc["mean"],
        "lower80": fc["lower80"],
        "upper80": fc["upper80"],
        "lower95": fc["lower95"],
        "upper95": fc["upper95"],
    }


def _build_forecast_chart(
    y_obs: list[float],
    t_obs: list[float],
    base_rids: list[int],
    fc: dict[str, Any],
    has_time: bool,
    y_label: str,
    plot_type: Literal["points", "line", "both"],
    show_observed: bool,
    width: int = 660,
    height: int = 340,
) -> alt.Chart:
    """Build theme-free Vega-Lite v6 ARIMA forecast fan plot (80% + 95% intervals + observed)."""
    n_obs = len(y_obs)
    h = len(fc["mean"])
    if not has_time:
        x_title = "t"
        obs_t = [float(v) for v in t_obs]
        fc_t = [float(v) for v in fc["t"]]
    else:
        x_title = "Observation step"
        obs_t = [float(i + 1) for i in range(n_obs)]
        fc_t = [float(n_obs + i + 1) for i in range(h)]

    fc_df = pl.DataFrame(
        {
            "t": fc_t,
            "mean": fc["mean"],
            "lower80": fc["lower80"],
            "upper80": fc["upper80"],
            "lower95": fc["lower95"],
            "upper95": fc["upper95"],
            "series": ["Forecast"] * h,
        }
    )

    all_y = list(fc["lower95"]) + list(fc["upper95"]) + list(fc["mean"])
    if show_observed:
        all_y.extend([v for v in y_obs if math.isfinite(v)])
    y_lo, y_hi = float(min(all_y)), float(max(all_y))
    y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    y_scale = alt.Scale(domain=[y_lo - y_pad, y_hi + y_pad], zero=False)
    x_scale = alt.Scale(zero=False)

    layers: list[alt.Chart] = [
        alt.Chart(fc_df)
        .mark_area(opacity=0.14, clip=True)
        .encode(
            x=alt.X("t:Q", title=x_title, scale=x_scale),
            y=alt.Y("lower95:Q", title=y_label, scale=y_scale),
            y2="upper95:Q",
        ),
        alt.Chart(fc_df)
        .mark_area(opacity=0.26, clip=True)
        .encode(
            x=alt.X("t:Q", title=x_title, scale=x_scale),
            y=alt.Y("lower80:Q", title=y_label, scale=y_scale),
            y2="upper80:Q",
        ),
    ]

    domain = ["Observed", "Forecast"] if show_observed else ["Forecast"]
    color_enc = alt.Color(
        "series:N",
        title="Series",
        scale=alt.Scale(domain=domain),
        legend=alt.Legend(title="Series"),
    )

    comb_rows: list[dict[str, Any]] = []
    if show_observed:
        for i, (tv, yv, rid) in enumerate(zip(obs_t, y_obs, base_rids)):
            comb_rows.append(
                {
                    "_row_id": int(rid),
                    "step": i,
                    "t": tv,
                    "y": float(yv) if math.isfinite(yv) else None,
                    "series": "Observed",
                }
            )
    for j, (tv, yv) in enumerate(zip(fc_t, fc["mean"])):
        comb_rows.append(
            {
                "_row_id": -1 - j,
                "step": n_obs + j,
                "t": tv,
                "y": float(yv),
                "series": "Forecast",
            }
        )
    comb_df = pl.DataFrame(
        comb_rows,
        schema={"_row_id": pl.Int64, "step": pl.Int64, "t": pl.Float64, "y": pl.Float64, "series": pl.String},
    )

    if plot_type in ("line", "both"):
        layers.append(
            alt.Chart(comb_df)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(
                x=alt.X("t:Q", title=x_title, scale=x_scale),
                y=alt.Y("y:Q", title=y_label, scale=y_scale),
                color=color_enc,
                order=alt.Order("step:Q"),
            )
        )
    if plot_type in ("points", "both"):
        pt_df = comb_df.filter(pl.col("y").is_not_null())
        layers.append(
            alt.Chart(pt_df)
            .mark_circle(size=42, clip=True)
            .encode(
                x=alt.X("t:Q", title=x_title, scale=x_scale),
                y=alt.Y("y:Q", title=y_label, scale=y_scale),
                color=color_enc,
                tooltip=[
                    alt.Tooltip("series:N", title="Series"),
                    alt.Tooltip("t:Q", format=".3f", title=x_title),
                    alt.Tooltip("y:Q", format=".4f", title=y_label),
                ],
            )
        )

    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=width, height=height)
    )


# ── Main @jasp.analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("ARIMATimeSeries")
def arima_time_series(data: jasp.Dataset, opts: ARIMATimeSeriesOptions) -> jasp.Report:
    """Classical ARIMA / SARIMAX analysis."""
    report = jasp.Report()

    model_cols = [
        jasp.TableColumn(key="sigma", label="\u03c3\u00b2", type="number"),
        jasp.TableColumn(key="ll", label="Log-Likelihood", type="number"),
        jasp.TableColumn(key="aicc", label="AICc", type="number"),
        jasp.TableColumn(key="aic", label="AIC", type="number"),
        jasp.TableColumn(key="bic", label="BIC", type="number"),
    ]
    coef_cols = [
        jasp.TableColumn(key="coefficients", label="", type="string"),
        jasp.TableColumn(key="estimate", label="Estimate", type="number"),
        jasp.TableColumn(key="SE", label="Standard Error", type="number"),
        jasp.TableColumn(key="t", label="t", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
        jasp.TableColumn(key="lower", label="Lower", type="number", overtitle="95% CI"),
        jasp.TableColumn(key="upper", label="Upper", type="number", overtitle="95% CI"),
    ]

    if not opts.dependent:
        report.table("arima_model_summary", "Model Summary", columns=model_cols, rows=[])
        report.table("arima_coefficients", "Coefficients", columns=coef_cols, rows=[])
        return report

    proj_cols = list(dict.fromkeys([c for c in [opts.dependent, opts.time, *opts.covariates] if c]))
    sub = data.select(proj_cols)
    dep_disp = data.display_name(opts.dependent)
    time_disp = data.display_name(opts.time) if opts.time else "t"
    cov_disp = [data.display_name(c) for c in opts.covariates]
    dep_meta_obj = data.column_meta(opts.dependent)
    time_meta_obj = data.column_meta(opts.time) if opts.time else None
    dep_meta_dict = (
        jasp.column_meta_to_dict(dep_meta_obj)
        if (
            dep_meta_obj.semantic in ("currency", "percent", "unit", "fixed", "scientific")
            or dep_meta_obj.data_type in ("duration", "time")
        )
        else None
    )
    time_meta_dict = (
        jasp.column_meta_to_dict(time_meta_obj)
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
        tuple(opts.covariates),
    )

    for note in prep.get("notes") or []:
        report.callout(
            note["id"],
            note["text"],
            level=note.get("level", "info"),  # type: ignore[arg-type]
            title=note.get("title"),
        )

    if prep.get("error"):
        report.callout("arima_filter_error", prep["error"], level="error", title="ARIMA")
        return report

    if prep.get("empty"):
        report.callout("arima_empty", "No observations available.", level="warning", title="ARIMA")
        return report

    y_list: list[float] = prep["y"]
    t_list: list[float] = prep["t"]
    is_date: bool = prep["is_date"]
    base_rids: list[int] = prep["base_rids"]
    has_time_assigned = bool(opts.time)

    # Position 1: Observed Time Series Plot
    if opts.time_series_plot:
        ts_out = build_ts_plot_step(
            y_list,
            t_list,
            base_rids,
            is_date,
            dep_disp,
            time_disp if (opts.time and prep.get("time_valid")) else "t",
            opts.time_series_plot_type,
            opts.time_series_plot_distribution,
            660,
            320,
            time_meta_dict,
            dep_meta_dict,
        )
        if "error" in ts_out:
            report.callout("arima_ts_plot_err", ts_out["error"], level="warning", title="Observed Time Series Plot")
        else:
            report.plot(
                "arima_ts_plot",
                "Observed Time Series Plot",
                ts_out["chart"],
                width=ts_out["width"],
                height=ts_out["height"],
            )

    # Fit ARIMA / SARIMAX
    fit = fit_arima_step(
        y_list,
        prep["cov_cols"],
        cov_disp,
        opts.model_specification,
        opts.model_specification_auto_ic if opts.model_specification == "auto" else "aicc",
        opts.intercept,
        opts.seasonal,
        opts.period_specification if opts.seasonal else "custom",
        opts.m if (opts.seasonal and opts.period_specification == "custom") else 1,
        opts.p if opts.model_specification == "custom" else 0,
        opts.d if opts.model_specification == "custom" else 0,
        opts.q if opts.model_specification == "custom" else 0,
        opts.P if (opts.model_specification == "custom" and opts.seasonal) else 0,
        opts.D if (opts.model_specification == "custom" and opts.seasonal) else 0,
        opts.Q if (opts.model_specification == "custom" and opts.seasonal) else 0,
    )

    if fit.get("error"):
        report.callout("arima_fit_error", fit["error"], level="error", title="ARIMA")
        return report

    # Position 3: Model Summary Table
    ms_notes = (
        [jasp.Footnote(id="fn_seasonal", text=fit["seasonal_note"])]
        if fit.get("seasonal_note")
        else None
    )
    report.table(
        "arima_model_summary",
        "Model Summary",
        columns=model_cols,
        rows=[
            {
                "sigma": fit["sigma2"],
                "ll": fit["loglik"],
                "aicc": fit["aicc"],
                "aic": fit["aic"],
                "bic": fit["bic"],
            }
        ],
        footnotes=ms_notes,
    )

    # Position 4: Coefficients Table (exact order & formatting matching ARIMATimeSeries.R)
    p_f, d_f, q_f = fit["order"]
    P_f, D_f, Q_f, m_f = fit["seasonal_order"]
    if P_f >= 1 or D_f >= 1 or Q_f >= 1:
        order_fn = f"An ARIMA({p_f}, {d_f}, {q_f})({P_f}, {D_f}, {Q_f})[{m_f}] model was fitted."
    else:
        order_fn = f"An ARIMA({p_f}, {d_f}, {q_f}) model was fitted."

    coef_fns: list[jasp.Footnote] = [jasp.Footnote(id="fn_order", text=order_fn)]
    coef_rows: list[dict[str, Any]] = []

    raw_names: list[str] = fit["coef_names"]
    raw_est: list[float] = fit["coef"]
    raw_se: list[float] = fit["se"]

    if len(raw_est) == 0:
        coef_fns.append(
            jasp.Footnote(
                id="fn_nocoef",
                text=(
                    "The selected model has no coefficients to report. Only the residual variance is "
                    "estimated; it is shown in the model summary."
                ),
            )
        )
    else:
        df_t = max(1, int(fit["nobs"]) - len(raw_est))
        t_crit = float(sp_stats.t.ppf(0.975, df=df_t))

        # Reorder intercept first, drift second, then AR, MA, SAR, SMA, covariates (matching Classic)
        idx_order: list[int] = []
        if "intercept" in raw_names:
            idx_order.append(raw_names.index("intercept"))
        if "drift" in raw_names:
            idx_order.append(raw_names.index("drift"))
        for idx_i, nm in enumerate(raw_names):
            if nm not in ("intercept", "drift"):
                idx_order.append(idx_i)

        def _pretty_coef_name(nm: str) -> str:
            if nm == "intercept":
                return "Intercept"
            if nm == "drift":
                return "Drift"
            if nm.startswith("ar") and nm[2:].isdigit():
                return f"AR({nm[2:]})"
            if nm.startswith("ma") and nm[2:].isdigit():
                return f"MA({nm[2:]})"
            if nm.startswith("sar") and nm[3:].isdigit():
                return f"seasonal AR({nm[3:]})"
            if nm.startswith("sma") and nm[3:].isdigit():
                return f"seasonal MA({nm[3:]})"
            return nm

        for idx_i in idx_order:
            est_v = float(raw_est[idx_i])
            se_v = float(raw_se[idx_i])
            if math.isfinite(se_v) and se_v > 0.0:
                t_v = est_v / se_v
                p_v = float(2.0 * sp_stats.t.sf(abs(t_v), df=df_t))
                me = t_crit * se_v
                lo_v, hi_v = est_v - me, est_v + me
            else:
                t_v = p_v = lo_v = hi_v = math.nan
            coef_rows.append(
                {
                    "coefficients": _pretty_coef_name(raw_names[idx_i]),
                    "estimate": est_v,
                    "SE": se_v,
                    "t": t_v,
                    "p": p_v,
                    "lower": lo_v,
                    "upper": hi_v,
                }
            )

    report.table(
        "arima_coefficients",
        "Coefficients",
        columns=coef_cols,
        rows=coef_rows,
        footnotes=coef_fns,
    )

    # Position 5: Residual Diagnostics Section
    resid_list: list[float] = fit["residuals"]
    any_resid_plot = bool(
        opts.residual_time_series or opts.residual_acf or opts.residual_ljung_box or opts.residual_qq
    )
    if any_resid_plot:
        sub_rep = jasp.Report()
        if opts.residual_time_series:
            rts_out = build_ts_plot_step(
                resid_list,
                t_list,
                base_rids,
                is_date,
                "Residuals",
                time_disp if (opts.time and prep.get("time_valid")) else "t",
                opts.residual_time_series_type,
                opts.residual_time_series_distribution,
                660,
                320,
                time_meta_dict,
                None,
            )
            if "error" in rts_out:
                sub_rep.callout("arima_resid_ts_err", rts_out["error"], level="warning", title="Time Series Plot")
            else:
                sub_rep.plot(
                    "arima_resid_ts_plot",
                    "Time Series Plot",
                    rts_out["chart"],
                    width=rts_out["width"],
                    height=rts_out["height"],
                )
                if any(not math.isfinite(v) for v in resid_list) and opts.residual_time_series_distribution in (
                    "density",
                    "histogram",
                ):
                    sub_rep.callout(
                        "arima_resid_ts_missing",
                        "Missing residuals appear as gaps in the time-series plot and are excluded from the distribution.",
                        level="info",
                        title="Missing Residuals",
                    )

        if opts.residual_acf:
            racf_out = build_acf_pacf_step(
                resid_list,
                "ACF",
                opts.residual_max_lag,
                opts.residual_acf_zero_lag,
                opts.residual_acf_ci,
                opts.residual_acf_ci_level if opts.residual_acf_ci else 0.95,
                "whiteNoise",
                opts.residual_acf_na_action,
                480,
                320,
            )
            if "error" in racf_out:
                sub_rep.callout(
                    "arima_resid_acf_err", racf_out["error"], level="warning", title="Autocorrelation Function Plot"
                )
            else:
                sub_rep.plot(
                    "arima_resid_acf_plot",
                    "Autocorrelation Function Plot",
                    racf_out["chart"],
                    caption=racf_out.get("note"),
                    width=racf_out["width"],
                    height=racf_out["height"],
                )
                if racf_out.get("note"):
                    sub_rep.callout("arima_resid_acf_note", racf_out["note"], level="info", title="Residual ACF Note")

        if opts.residual_ljung_box:
            lb_out = compute_ljung_box_step(
                resid_list,
                opts.residual_max_lag,
                p_f + q_f,
                opts.residual_ljung_box_na_action,
                opts.ljung_box_significance_level,
                480,
                320,
            )
            if lb_out.get("error"):
                sub_rep.callout("arima_ljung_box_err", lb_out["error"], level="warning", title="Ljung-Box Plot")
            else:
                sub_rep.plot(
                    "arima_ljung_box_plot",
                    "Ljung-Box Plot",
                    lb_out["chart"],
                    caption=lb_out.get("note"),
                    width=lb_out["width"],
                    height=lb_out["height"],
                )
                if lb_out.get("note"):
                    sub_rep.callout("arima_ljung_box_note", lb_out["note"], level="info", title="Ljung-Box Note")

        if opts.residual_qq:
            fin_res_pairs = [(float(v), int(r)) for v, r in zip(resid_list, base_rids) if math.isfinite(v)]
            if len(fin_res_pairs) < 2:
                sub_rep.callout(
                    "arima_resid_qq_err",
                    "At least 2 finite residuals are required for the Q-Q plot.",
                    level="warning",
                    title="Q-Q Plot",
                )
            else:
                res_vals = np.array([v for v, _ in fin_res_pairs], dtype=np.float64)
                res_rids = np.array([r for _, r in fin_res_pairs], dtype=np.int64)
                qq_chart = jg.qq_plot(res_vals, row_ids=res_rids, width=440, height=340)
                sub_rep.plot("arima_resid_qq_plot", "Q-Q Plot", qq_chart, width=440, height=340)

        report.section("arima_resid_diagnostics", "Residual Diagnostics Plots", sub_rep.to_document().nodes)

    # Save residuals to dataset
    if opts.residual_saved_to_data and opts.residual_column.strip():
        col_vals = [None if (v is None or not math.isfinite(v)) else float(v) for v in resid_list]
        report.output_column(
            "residuals",
            name=opts.residual_column.strip(),
            values=col_vals,
            row_ids=base_rids,
            column_type="scale",
            description=f"ARIMA residuals for {dep_disp}",
        )

    # Position 6 & 7: Forecasting (Plot, Table, and Live Output Dataset)
    wants_forecast = bool(
        opts.forecast_length > 0
        and (
            opts.forecast_time_series
            or opts.forecast_table
            or opts.forecast_save_to_dataset
            or bool(opts.forecast_save.strip())
        )
    )
    if wants_forecast:
        cov_future: list[list[float]] | None = None
        if opts.covariates:
            # Future covariates come from the ordered raw dataset rows immediately after the final modeled row
            sel_raw_idx: list[int] = prep["selected_raw_indices"]
            last_raw = sel_raw_idx[-1]
            n_raw = int(prep["n_raw"])
            avail = n_raw - 1 - last_raw
            if avail <= 0:
                report.callout(
                    "arima_fc_cov_err",
                    (
                        "When 'Covariates' are used in the model, predictions cannot be carried out unless "
                        "the covariates are also observed for the predicted period."
                    ),
                    level="error",
                    title="Forecasting",
                )
                return report
            if opts.forecast_length > avail:
                plural = "" if len(opts.covariates) == 1 else "s"
                report.callout(
                    "arima_fc_cov_err",
                    f"Not enough observations in the covariate{plural}. The maximum number of forecasts is {avail}.",
                    level="error",
                    title="Forecasting",
                )
                return report
            cov_future = [
                col[last_raw + 1 : last_raw + 1 + opts.forecast_length]
                for col in prep["raw_cov_cols"]
            ]

        fc = build_arima_forecast_step(
            fit,
            y_list,
            t_list,
            base_rids,
            has_time_assigned,
            prep["cov_cols"],
            cov_future,
            opts.forecast_length,
        )
        if fc.get("error"):
            report.callout("arima_fc_err", fc["error"], level="error", title="Forecasting")
            return report

        if opts.forecast_time_series:
            fc_chart = _build_forecast_chart(
                y_list,
                t_list,
                base_rids,
                fc,
                has_time_assigned,
                dep_disp,
                opts.forecast_time_series_type,
                opts.forecast_time_series_observed,
                660,
                340,
            )
            report.plot("arima_forecast_plot", "Forecast Time Series Plot", fc_chart, width=660, height=340)

        if opts.forecast_table:
            t_col_title = "Steps ahead" if has_time_assigned else "t"
            fc_cols = [
                jasp.TableColumn(key="t", label=t_col_title, type="string"),
                jasp.TableColumn(key="y", label=dep_disp, type="number"),
                jasp.TableColumn(key="lower80", label="Lower", type="number", overtitle="80% Prediction Interval"),
                jasp.TableColumn(key="upper80", label="Upper", type="number", overtitle="80% Prediction Interval"),
                jasp.TableColumn(key="lower95", label="Lower", type="number", overtitle="95% Prediction Interval"),
                jasp.TableColumn(key="upper95", label="Upper", type="number", overtitle="95% Prediction Interval"),
            ]
            fc_rows = [
                {
                    "t": str(tv),
                    "y": float(yv),
                    "lower80": float(l80),
                    "upper80": float(u80),
                    "lower95": float(l95),
                    "upper95": float(u95),
                }
                for tv, yv, l80, u80, l95, u95 in zip(
                    fc["t"], fc["mean"], fc["lower80"], fc["upper80"], fc["lower95"], fc["upper95"]
                )
            ]
            report.table("arima_forecasts", "Forecasts", columns=fc_cols, rows=fc_rows)

        if opts.forecast_save_to_dataset or bool(opts.forecast_save.strip()):
            time_col_name = "stepAhead" if has_time_assigned else "t"
            ds_title = opts.forecast_save.strip() or f"Forecasts ({dep_disp})"
            fc_df = pl.DataFrame(
                {
                    time_col_name: [int(tv) for tv in fc["t"]],
                    dep_disp: [float(v) for v in fc["mean"]],
                    "lower80": [float(v) for v in fc["lower80"]],
                    "upper80": [float(v) for v in fc["upper80"]],
                    "lower95": [float(v) for v in fc["lower95"]],
                    "upper95": [float(v) for v in fc["upper95"]],
                }
            )
            report.output_dataset(
                "forecasts",
                title=ds_title,
                data=fc_df,
                column_types={
                    time_col_name: "scale",
                    dep_disp: "scale",
                    "lower80": "scale",
                    "upper80": "scale",
                    "lower95": "scale",
                    "upper95": "scale",
                },
                description=f"{opts.forecast_length}-step-ahead ARIMA forecasts for {dep_disp}",
            )

    return report
