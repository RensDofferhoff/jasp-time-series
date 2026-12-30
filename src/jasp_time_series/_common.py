"""Shared QML coercion, strict Time/Date preparation, ACF/PACF, and Vega-Lite v6 plot helpers for `jaspTimeSeriesNeo`."""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg
from jasp_stats import bw_nrd0


# ── QML Wire Unwrapping & Coercion ───────────────────────────────────────────


def unwrap_jasp_float(val: Any) -> Any:
    """Recursively unwrap JASP wire float sentinels `{"$jaspFloat": "Inf" | "-Inf" | "NaN"}`."""
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return math.inf
            if tag in ("-inf", "-infinity"):
                return -math.inf
            if tag in ("nan", "na"):
                return math.nan
            try:
                return float(val["$jaspFloat"])
            except (TypeError, ValueError):
                return math.nan
        return {k: unwrap_jasp_float(v) for k, v in val.items()}
    if isinstance(val, list):
        return [unwrap_jasp_float(x) for x in val]
    return val


def unwrap_qml(val: Any) -> Any:
    """Unwrap `{value, types}` / `{value, optionKey}` / `{"$jaspFloat": ...}` envelopes."""
    v = unwrap_jasp_float(val)
    if isinstance(v, dict) and "value" in v and ("types" in v or "optionKey" in v):
        return unwrap_jasp_float(v["value"])
    return v


def unwrap_component_scalar(val: Any) -> Any:
    """Unwrap QML `ComponentsList` 1-element list envelopes (e.g. `[0.5]` -> `0.5`)."""
    v = unwrap_qml(val)
    while isinstance(v, list) and len(v) == 1:
        v = unwrap_qml(v[0])
    if isinstance(v, list) and len(v) == 0:
        return None
    return v


def extract_qml_types(raw: Any) -> list[str]:
    """Extract `types` list from a QML `{value, types}` envelope."""
    if isinstance(raw, dict) and "types" in raw:
        t_raw = raw.get("types")
        if isinstance(t_raw, list):
            return [str(unwrap_component_scalar(t) or "") for t in t_raw if t is not None]
        if isinstance(t_raw, str) and t_raw:
            return [t_raw]
    return []


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_component_scalar(item)
            if isinstance(u, str) and u:
                out.append(u)
            elif u is not None and not isinstance(u, (dict, list)):
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def coerce_single_str(val: Any, default: str = "") -> str:
    v = unwrap_component_scalar(val)
    if v is None:
        return default
    if isinstance(v, list):
        first = unwrap_component_scalar(v[0]) if v else None
        return str(first) if first is not None else default
    return str(v)


def coerce_bool(val: Any, default: bool = False) -> bool:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return default


def coerce_float(val: Any, default: float = 0.0) -> float:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def coerce_int(val: Any, default: int = 0) -> int:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    try:
        f = float(v)
        if not math.isfinite(f):
            return default
        return int(round(f))
    except (TypeError, ValueError):
        return default


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    f = coerce_float(val, default)
    if not math.isfinite(f) or f <= 0.0:
        return default
    if 1.0 < f < 100.0:
        f = f / 100.0
    if f >= 1.0:
        return default
    return f


def normalize_alpha_level(val: Any, default: float = 0.05) -> float:
    """Normalize a QML CIField storing a significance level (e.g. defaultValue: 5 -> 0.05, or 0.05 -> 0.05)."""
    f = coerce_float(val, default)
    if not math.isfinite(f) or f <= 0.0:
        return default
    if 1.0 <= f < 100.0:
        f = f / 100.0
    if f >= 1.0:
        return default
    return f


def safe_slug_id(prefix: str, text: str, idx: int = 0) -> str:
    """Create a D11-token-free deterministic ASCII node ID."""
    decoded = jasp.decode(jasp.slug_node_id(text))
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", decoded).strip("_")
    return f"{prefix}_{idx}_{cleaned}" if cleaned else f"{prefix}_{idx}"


# ── Column Metadata & Numeric Helpers ────────────────────────────────────────


_DURATION_TIME_UNIT_TO_US: dict[str, float] = {"ns": 1e-3, "us": 1.0, "ms": 1e3}
_DURATION_UNIT_DIVISORS: dict[str, float] = {
    "ms": 1_000.0,
    "s": 1_000_000.0,
    "min": 60_000_000.0,
    "h": 3_600_000_000.0,
    "d": 86_400_000_000.0,
}


def column_meta_to_dict(meta: jasp.ColumnMeta | None) -> dict[str, Any] | None:
    """Serialize a `ColumnMeta` to a plain dict for CAS-safe step boundaries, or `None` if plain."""
    if meta is None:
        return None
    has_rich = bool(
        meta.semantic
        or meta.currency_code
        or meta.timezone
        or meta.decimals is not None
        or meta.duration_unit
        or meta.unit_label
        or meta.date_format
        or meta.data_type in ("date", "datetime", "time", "duration", "decimal", "boolean")
    )
    if not has_rich:
        return None
    return {
        "name": meta.name,
        "display_name": meta.display_name,
        "measure": meta.measure,
        "data_type": meta.data_type,
        "semantic": meta.semantic,
        "currency_code": meta.currency_code,
        "timezone": meta.timezone,
        "decimals": meta.decimals,
        "decimal_scale": meta.decimal_scale,
        "duration_unit": meta.duration_unit,
        "unit_label": meta.unit_label,
        "date_format": meta.date_format,
    }


def series_to_numeric_float(
    series: pl.Series,
    meta: jasp.ColumnMeta | None = None,
    *,
    name: str | None = None,
) -> pl.Series:
    """Convert numeric, `Decimal`, `Duration`, or `Time` Polars Series to `Float64`."""
    out_name = name if name is not None else series.name
    if isinstance(series.dtype, pl.Duration):
        tu = getattr(series.dtype, "time_unit", "us") or "us"
        to_us = _DURATION_TIME_UNIT_TO_US.get(tu, 1.0)
        du = meta.duration_unit if (meta is not None and meta.duration_unit in _DURATION_UNIT_DIVISORS) else "s"
        divisor = _DURATION_UNIT_DIVISORS[du]
        return (series.cast(pl.Int64).cast(pl.Float64) * (to_us / divisor)).alias(out_name)
    if series.dtype == pl.Time:
        return (series.cast(pl.Int64).cast(pl.Float64) / 1_000_000_000.0).alias(out_name)
    return series.cast(pl.Float64, strict=False).alias(out_name)


def safe_mean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return math.nan
    with np.errstate(over="ignore", invalid="ignore"):
        mu = float(np.mean(arr))
    if math.isfinite(mu):
        return mu
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0 or not math.isfinite(scale):
        return math.nan
    return float(np.mean(arr / scale)) * scale


def safe_std(values: np.ndarray, *, ddof: int = 1) -> float:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n <= ddof or not bool(np.all(np.isfinite(arr))):
        return math.nan
    if bool(np.all(arr == arr[0])):
        return 0.0
    mu = safe_mean(arr)
    if not math.isfinite(mu):
        return math.nan
    d = arr - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0:
        return 0.0
    if not math.isfinite(scale):
        return math.nan
    ds = d / scale
    return float(scale * math.sqrt(float(np.dot(ds, ds)) / (n - ddof)))


def safe_var(values: np.ndarray, *, ddof: int = 1) -> float:
    sd = safe_std(values, ddof=ddof)
    if not math.isfinite(sd):
        return math.nan
    with np.errstate(over="ignore"):
        return float(sd * sd)


def safe_corrcoef_pair(xi: np.ndarray, xj: np.ndarray) -> float:
    n = len(xi)
    if n < 2:
        return math.nan
    di = xi - safe_mean(xi)
    dj = xj - safe_mean(xj)
    si = float(np.max(np.abs(di)))
    sj = float(np.max(np.abs(dj)))
    if si == 0.0 or sj == 0.0 or not (math.isfinite(si) and math.isfinite(sj)):
        return math.nan
    ui = di / si
    uj = dj / sj
    denom = math.sqrt(float(np.dot(ui, ui)) * float(np.dot(uj, uj)))
    if denom == 0.0 or not math.isfinite(denom):
        return math.nan
    r = float(np.dot(ui, uj)) / denom
    return float(max(-1.0, min(1.0, r)))


def safe_bw_nrd0(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return 1.0
    if bool(np.all(arr == arr[0])):
        lo = abs(float(arr[0])) if abs(float(arr[0])) > 0.0 else 1.0
        return 0.9 * lo * (n ** (-0.2))
    mu = safe_mean(arr)
    d = arr - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0 or not math.isfinite(scale):
        return 1.0
    return float(bw_nrd0(d / scale)) * scale


def fft_gaussian_kde(
    values: np.ndarray,
    *,
    n_grid: int = 256,
    bw: float | None = None,
    cut: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast O(N + M log M) binned FFT Gaussian KDE matching R `stats::density.default`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        raise ValueError("KDE requires at least 2 finite values")
    bandwidth = bw if (bw is not None and bw > 0.0) else safe_bw_nrd0(arr)
    if bandwidth <= 0.0 or not math.isfinite(bandwidth):
        raise ValueError("KDE bandwidth must be positive and finite")

    mu = safe_mean(arr)
    d = arr - mu
    scale = max(float(np.max(np.abs(d))), bandwidth)
    if scale <= 0.0 or not math.isfinite(scale):
        scale = 1.0
    u = d / scale
    bw_u = bandwidth / scale

    lo = float(u.min()) - cut * bw_u
    hi = float(u.max()) + cut * bw_u
    if hi <= lo:
        hi = lo + 1.0
    m = 1
    while m < n_grid:
        m <<= 1
    step = (hi - lo) / (m - 1)
    pos = (u - lo) / step
    idx_lo = np.floor(pos).astype(np.int64)
    frac = pos - idx_lo
    weights = np.zeros(2 * m, dtype=np.float64)
    valid_lo = (idx_lo >= 0) & (idx_lo < m)
    valid_hi = (idx_lo + 1 >= 0) & (idx_lo + 1 < m)
    np.add.at(weights, idx_lo[valid_lo], (1.0 - frac[valid_lo]) / n)
    np.add.at(weights, idx_lo[valid_hi] + 1, frac[valid_hi] / n)

    kords = np.fft.fftfreq(2 * m, d=step)
    kernel_ft = np.exp(-2.0 * (math.pi * bw_u * kords) ** 2)
    y_full = np.fft.ifft(np.fft.fft(weights) * kernel_ft).real / step
    with np.errstate(over="ignore", under="ignore"):
        y_grid = np.maximum(0.0, y_full[:m]) / scale
    x_grid = mu + np.linspace(lo, hi, m) * scale
    return x_grid, y_grid, bandwidth


# ── Pure-NumPy Smoothers (OLS & Cleveland LOESS) ─────────────────────────────


def _loess_eval_weights(x: np.ndarray, x0: float, q: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    dist = np.abs(x - x0)
    idx = np.argsort(dist, kind="mergesort")[:q]
    d_max = float(dist[idx[-1]])
    if d_max <= 0.0:
        row = np.zeros(n, dtype=np.float64)
        row[idx] = 1.0 / len(idx)
        return idx, row

    u = dist[idx] / d_max
    w = np.where(u < 1.0, (1.0 - u**3) ** 3, 0.0)
    if int(np.sum(w > 0.0)) < min(3, q):
        u = dist[idx] / (d_max * 1.0001)
        w = (1.0 - u**3) ** 3

    x_sub = x[idx]
    xw = (x_sub - x0) / d_max
    n_uniq = int(np.unique(x_sub[w > 0.0]).size)
    deg = 2 if (n_uniq >= 3 and q >= 4) else (1 if n_uniq >= 2 else 0)

    while deg >= 1:
        cols = [np.ones(len(idx), dtype=np.float64), xw]
        if deg == 2:
            cols.append(xw * xw)
        X = np.column_stack(cols)
        XtW = X.T * w
        XtWX = XtW @ X
        e0 = np.zeros(deg + 1, dtype=np.float64)
        e0[0] = 1.0
        try:
            cond = float(np.linalg.cond(XtWX))
            if math.isfinite(cond) and cond < 1e10:
                c = np.linalg.solve(XtWX, e0)
                row = np.zeros(n, dtype=np.float64)
                row[idx] = c @ XtW
                return idx, row
        except np.linalg.LinAlgError:
            pass
        deg -= 1

    w_sum = float(np.sum(w))
    row = np.zeros(n, dtype=np.float64)
    row[idx] = w / w_sum if w_sum > 0.0 else (1.0 / len(idx))
    return idx, row


def _loess_1d(
    x: np.ndarray,
    y: np.ndarray,
    x_eval: np.ndarray,
    *,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, float]:
    n = len(x)
    if n < 3:
        if n == 2 and float(np.ptp(x)) > 0.0:
            slope, intercept = np.polyfit(x, y, 1)
            y_hat = intercept + slope * x_eval
        else:
            y_hat = np.full(len(x_eval), float(np.mean(y)), dtype=np.float64)
        return y_hat, np.zeros_like(y_hat), 1.0

    y_mid = 0.5 * (float(np.min(y)) + float(np.max(y)))
    y_scale = float(np.max(np.abs(y - y_mid)))
    ys = (y - y_mid) / y_scale if (y_scale > 0.0 and math.isfinite(y_scale)) else np.zeros_like(y)

    q = max(3, min(n, int(math.floor(span * n))))
    y_hat = np.empty(len(x_eval), dtype=np.float64)
    se_hat = np.empty(len(x_eval), dtype=np.float64)

    if n <= 1000:
        L = np.vstack([_loess_eval_weights(x, float(xi), q)[1] for xi in x])
        r = ys - (L @ ys)
        I_L = np.eye(n, dtype=np.float64) - L
        M = I_L.T @ I_L
        delta1 = max(1.0, float(np.trace(M)))
        delta2 = max(1.0, float(np.sum(M * M)))
        df_eff = max(1.0, (delta1 * delta1) / delta2)
        s = math.sqrt(max(0.0, float(np.sum(r * r)) / delta1))
        for idx, x0 in enumerate(x_eval.tolist()):
            _, l0 = _loess_eval_weights(x, float(x0), q)
            y_hat[idx] = y_mid + float(l0 @ ys) * y_scale
            se_hat[idx] = (s * math.sqrt(max(0.0, float(np.sum(l0 * l0))))) * y_scale
        return y_hat, se_hat, df_eff

    df_eff = float(max(1, n - 4))
    for idx, x0 in enumerate(x_eval.tolist()):
        dist = np.abs(x - float(x0))
        order = np.argpartition(dist, q - 1)[:q]
        d_max = float(np.max(dist[order]))
        if d_max <= 0.0:
            y_hat[idx] = safe_mean(y[order])
            se_hat[idx] = safe_std(y[order], ddof=1) / math.sqrt(q) if q > 1 else 0.0
            continue
        u = dist[order] / (d_max * 1.0001)
        w = (1.0 - u**3) ** 3
        x_sub = x[order]
        xw = (x_sub - float(x0)) / d_max
        yw = ys[order]
        n_uniq = int(np.unique(x_sub).size)
        deg = 2 if (n_uniq >= 3 and q >= 4) else (1 if n_uniq >= 2 else 0)
        if deg == 0:
            y_hat[idx] = y_mid + float(np.average(yw, weights=w)) * y_scale
            se_hat[idx] = 0.0
            continue
        cols = [np.ones(q, dtype=np.float64), xw] + ([xw * xw] if deg == 2 else [])
        X = np.column_stack(cols)
        xtwx = (X.T * w) @ X
        xtw2x = (X.T * (w * w)) @ X
        xtwy = (X.T * w) @ yw
        try:
            reg = xtwx + 1e-12 * np.eye(deg + 1)
            beta = np.linalg.solve(reg, xtwy)
            resid = yw - (X @ beta)
            eff_df = max(1.0, float(np.sum(w)) - (deg + 1))
            s2 = float(np.sum(w * resid * resid)) / eff_df
            inv_xtwx = np.linalg.inv(reg)
            cov = inv_xtwx @ xtw2x @ inv_xtwx
            y_hat[idx] = y_mid + float(beta[0]) * y_scale
            se_hat[idx] = math.sqrt(max(0.0, s2 * float(cov[0, 0]))) * y_scale
        except np.linalg.LinAlgError:
            y_hat[idx] = y_mid + float(np.average(yw, weights=w)) * y_scale
            se_hat[idx] = 0.0
    return y_hat, se_hat, df_eff


def fit_smoother_1d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "loess",
    ci_level: float = 0.95,
    n_grid: int = 80,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    n = len(x_arr)
    if n < 2:
        return None
    x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
    if x_max <= x_min:
        return None

    m = method.strip().lower()
    if m == "none":
        return None

    x_grid = np.linspace(x_min, x_max, n_grid)
    n_uniq = int(np.unique(x_arr).size)

    if m in ("loess", "smooth", "gam"):
        if n < 4 or n_uniq < 3:
            m = "lm"
        else:
            y_hat, se_hat, df_eff = _loess_1d(x_arr, y_arr, x_grid, span=span)
            t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=max(1.0, df_eff)))
            return (x_grid, y_hat, y_hat - t_crit * se_hat, y_hat + t_crit * se_hat)

    deg = 1
    if n <= deg + 1:
        xs = (x_arr - x_min) / (x_max - x_min)
        xg = (x_grid - x_min) / (x_max - x_min)
        X = np.vander(xs, N=deg + 1, increasing=True)
        Xg = np.vander(xg, N=deg + 1, increasing=True)
        beta, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
        y_hat = Xg @ beta
        return (x_grid, y_hat, y_hat.copy(), y_hat.copy())

    x_mid = 0.5 * (x_min + x_max)
    x_half = 0.5 * (x_max - x_min)
    xs = (x_arr - x_mid) / x_half
    xg = (x_grid - x_mid) / x_half
    y_min, y_max = float(y_arr.min()), float(y_arr.max())
    y_mid = 0.5 * (y_min + y_max)
    y_scale = float(np.max(np.abs(y_arr - y_mid)))
    ys = (y_arr - y_mid) / y_scale if (y_scale > 0.0 and math.isfinite(y_scale)) else np.zeros_like(y_arr)
    X = np.vander(xs, N=deg + 1, increasing=True)
    Xg = np.vander(xg, N=deg + 1, increasing=True)
    beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
    y_hat_s = Xg @ beta
    resid = ys - (X @ beta)
    df_resid = max(1, n - (deg + 1))
    s2 = float(np.sum(resid * resid)) / df_resid
    try:
        xtx_inv = np.linalg.pinv(X.T @ X)
        var_pred = np.maximum(0.0, s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1))
        se_hat_s = np.sqrt(var_pred)
    except np.linalg.LinAlgError:
        se_hat_s = np.zeros_like(y_hat_s)
    y_hat = y_mid + y_hat_s * y_scale
    se_hat = se_hat_s * y_scale
    t_crit = float(sp_stats.t.ppf(0.5 + 0.5 * ci_level, df=df_resid))
    return (x_grid, y_hat, y_hat - t_crit * se_hat, y_hat + t_crit * se_hat)


# ── Strict Time / Date Interpretation (exact port of .tsPrepareData) ─────────


_NUMBER_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_YEAR_MONTH_RE = re.compile(r"^[0-9]{4}\.[0-9]{1,2}$")
_SHORT_DATE_RE = re.compile(r"^([0-9]{1,2})[-/.]([0-9]{1,2})(?:[-/.]([0-9]{1,2}))?\.?$")
_DATE_RE = re.compile(
    r"^([0-9]{4}[-/.][0-9]{1,2}[-/.][0-9]{1,2}|[0-9]{1,2}[-/.][0-9]{1,2}[-/.][0-9]{4})"
    r"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(\.[0-9]+)?)?(Z|[+-][0-9]{2}:?[0-9]{2})?)?$"
)
_NONFINITE_STRS = frozenset({"Inf", "+Inf", "-Inf", "Infinity", "+Infinity", "-Infinity", "NaN", "NA"})

_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
_LOWER_EPOCH = (dt.datetime(1, 1, 1, tzinfo=dt.timezone.utc) - _EPOCH).total_seconds()
_UPPER_EPOCH = (dt.datetime(9999, 12, 31, tzinfo=dt.timezone.utc) - _EPOCH).total_seconds() + 86400.0


def _valid_gregorian_date(year: int, month: int, day: int) -> bool:
    if year < 1 or year > 9999 or month < 1 or month > 12 or day < 1:
        return False
    leap = (year % 4 == 0) and (year % 100 != 0 or year % 400 == 0)
    days = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    return day <= days[month - 1]


def _is_short_date(text: str) -> bool:
    m = _SHORT_DATE_RE.match(text)
    if not m:
        return False
    a, b = int(m.group(1)), int(m.group(2))
    return 1 <= a <= 31 and 1 <= b <= 31 and min(a, b) <= 12


def _utc_epoch_seconds(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    second: float,
    offset_sec: int,
) -> float:
    base = dt.datetime(year, month, day, tzinfo=dt.timezone.utc)
    return (base - _EPOCH).total_seconds() + hour * 3600.0 + minute * 60.0 + second - float(offset_sec)


def epoch_to_iso_utc(epoch_sec: float) -> str:
    d = _EPOCH + dt.timedelta(seconds=epoch_sec)
    if d.microsecond:
        return d.strftime("%Y-%m-%dT%H:%M:%S.") + f"{d.microsecond:06d}".rstrip("0") + "Z"
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def epoch_to_display_utc(epoch_sec: float) -> str:
    d = _EPOCH + dt.timedelta(seconds=epoch_sec)
    if d.hour == 0 and d.minute == 0 and d.second == 0 and d.microsecond == 0:
        return d.strftime("%Y-%m-%d")
    return d.strftime("%Y-%m-%d %H:%M:%S")


def interpret_time_values(values: list[Any], dtype: pl.DataType | None = None) -> dict[str, Any]:
    """Strict Time column interpreter matching `jaspDescriptives` / `jaspTimeSeries` `.tsInterpretTime`."""
    n = len(values)
    if n == 0:
        return {"t": [], "status": "invalid", "affected_rows": [], "reason": "unsupported", "date_conventions": []}

    def _fallback(status: str, rows: list[int], reason: str = "unsupported") -> dict[str, Any]:
        return {
            "t": [float(i + 1) for i in range(n)],
            "status": status,
            "affected_rows": rows,
            "reason": reason,
            "date_conventions": [],
        }

    # Native Date / Datetime columns
    if dtype is not None and (dtype == pl.Date or isinstance(dtype, pl.Datetime)):
        epochs: list[float] = []
        bad: list[int] = []
        for idx, v in enumerate(values):
            if v is None:
                bad.append(idx)
                epochs.append(math.nan)
            elif isinstance(v, dt.datetime):
                v_utc = v.astimezone(dt.timezone.utc) if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)
                epochs.append((v_utc - _EPOCH).total_seconds())
            elif isinstance(v, dt.date):
                v_utc = dt.datetime(v.year, v.month, v.day, tzinfo=dt.timezone.utc)
                epochs.append((v_utc - _EPOCH).total_seconds())
            else:
                bad.append(idx)
                epochs.append(math.nan)
        if bad:
            return _fallback("invalid", bad, "missing")
        return {"t": epochs, "status": "date", "affected_rows": [], "reason": None, "date_conventions": []}

    # Native numeric columns (including Decimal128)
    if dtype is not None and (dtype.is_float() or dtype.is_integer() or isinstance(dtype, pl.Decimal)):
        nums: list[float] = []
        bad = []
        for idx, v in enumerate(values):
            if v is None:
                bad.append(idx)
                nums.append(math.nan)
            else:
                f = float(v)
                if not math.isfinite(f):
                    bad.append(idx)
                nums.append(f)
        if bad:
            return _fallback("invalid", bad, "missing")
        return {"t": nums, "status": "numeric", "affected_rows": [], "reason": None, "date_conventions": []}

    # Text / Categorical / Enum values
    texts: list[str | None] = [None if v is None else str(v).strip() for v in values]
    bad_missing: list[int] = []
    for idx, t in enumerate(texts):
        if t is None or t == "" or t in _NONFINITE_STRS:
            bad_missing.append(idx)
    if bad_missing:
        return _fallback("invalid", bad_missing, "missing")

    non_null_texts = [t for t in texts if t is not None]
    if all(_NUMBER_RE.match(t) is not None for t in non_null_texts):
        nums_s: list[float] = []
        bad_nf: list[int] = []
        for idx, t in enumerate(non_null_texts):
            try:
                f = float(t)
            except ValueError:
                f = math.nan
            if not math.isfinite(f):
                bad_nf.append(idx)
            nums_s.append(f)
        if bad_nf:
            return _fallback("invalid", bad_nf, "missing")

        if all(_YEAR_MONTH_RE.match(t) is not None for t in non_null_texts):
            years_ym = [int(t.split(".")[0]) for t in non_null_texts]
            months_ym = [int(t.split(".")[1]) for t in non_null_texts]
            if all(y >= 1 and 1 <= m <= 12 for y, m in zip(years_ym, months_ym)):
                order_idx = sorted(range(n), key=lambda k: (nums_s[k], k))
                periods = [years_ym[k] * 12 + months_ym[k] for k in order_idx]
                ordered_vals = [nums_s[k] for k in order_idx]
                conflicts: set[int] = set()
                for j in range(n - 1):
                    pdiff = periods[j + 1] - periods[j]
                    vdiff = ordered_vals[j + 1] - ordered_vals[j]
                    if pdiff < 0 or (vdiff == 0.0 and pdiff != 0):
                        conflicts.add(order_idx[j])
                        conflicts.add(order_idx[j + 1])
                if conflicts:
                    return _fallback("ambiguous", sorted(conflicts), "yearMonth")
        return {"t": nums_s, "status": "numeric", "affected_rows": [], "reason": None, "date_conventions": []}

    # Strict date / datetime parsing
    kinds = ["invalid"] * n
    years = [0] * n
    months = [0] * n
    days = [0] * n
    hours = [0] * n
    minutes = [0] * n
    seconds = [0.0] * n
    offsets = [0] * n
    has_zone = [False] * n
    dmy_ok = [False] * n
    mdy_ok = [False] * n
    local_first = [0] * n
    local_second = [0] * n

    for idx, t in enumerate(non_null_texts):
        m = _DATE_RE.match(t)
        if not m:
            if _is_short_date(t):
                kinds[idx] = "ambiguous"
            continue
        date_txt = m.group(1)
        seps = re.sub(r"[0-9]", "", date_txt)
        if len(seps) != 2 or seps[0] != seps[1]:
            continue
        parts = re.split(r"[-/.]", date_txt)
        hr = int(m.group(2)) if m.group(2) else 0
        mn = int(m.group(3)) if m.group(3) else 0
        sec = float((m.group(4) or "0") + (m.group(5) or "")) if m.group(4) else 0.0
        if hr > 23 or mn > 59 or (not math.isfinite(sec)) or sec >= 60.0:
            continue
        zone = m.group(6) or ""
        off_s = 0
        if zone:
            has_zone[idx] = True
            if zone != "Z":
                z_clean = zone.replace(":", "")
                zh = int(z_clean[1:3])
                zm = int(z_clean[3:5])
                if zh > 23 or zm > 59:
                    continue
                off_s = (zh * 3600 + zm * 60) * (-1 if z_clean[0] == "-" else 1)
        hours[idx], minutes[idx], seconds[idx], offsets[idx] = hr, mn, sec, off_s

        if len(parts[0]) == 4:
            yr, mo, dy = int(parts[0]), int(parts[1]), int(parts[2])
            if _valid_gregorian_date(yr, mo, dy):
                years[idx], months[idx], days[idx] = yr, mo, dy
                kinds[idx] = "ymd"
        else:
            yr, p1, p2 = int(parts[2]), int(parts[0]), int(parts[1])
            years[idx] = yr
            local_first[idx], local_second[idx] = p1, p2
            dmy_ok[idx] = _valid_gregorian_date(yr, p2, p1)
            mdy_ok[idx] = _valid_gregorian_date(yr, p1, p2)
            if dmy_ok[idx] or mdy_ok[idx]:
                kinds[idx] = "local"

    inconsistent: list[int] = []
    local_indices = [i for i, k in enumerate(kinds) if k == "local"]
    all_dmy = False
    if local_indices:
        all_dmy = all(dmy_ok[i] for i in local_indices)
        all_mdy = all(mdy_ok[i] for i in local_indices)
        if all_dmy ^ all_mdy:
            for i in local_indices:
                if all_dmy:
                    days[i], months[i] = local_first[i], local_second[i]
                else:
                    months[i], days[i] = local_first[i], local_second[i]
        else:
            for i in local_indices:
                kinds[i] = "ambiguous" if (all_dmy and all_mdy) else "invalid"
            if not all_dmy and not all_mdy:
                inconsistent = list(local_indices)

    date_rows = [i for i, k in enumerate(kinds) if k in ("ymd", "local")]
    if date_rows and any(has_zone[i] for i in date_rows) and not all(has_zone[i] for i in date_rows):
        for i in date_rows:
            kinds[i] = "ambiguous"

    if inconsistent:
        return _fallback("invalid", inconsistent, "inconsistent")
    if any(k == "invalid" for k in kinds):
        return _fallback("invalid", [i for i, k in enumerate(kinds) if k == "invalid"])
    if any(k == "ambiguous" for k in kinds):
        return _fallback("ambiguous", [i for i, k in enumerate(kinds) if k == "ambiguous"])

    epochs_out: list[float] = []
    bad_range: list[int] = []
    for i in range(n):
        ep = _utc_epoch_seconds(years[i], months[i], days[i], hours[i], minutes[i], seconds[i], offsets[i])
        if (not math.isfinite(ep)) or ep < _LOWER_EPOCH or ep >= _UPPER_EPOCH:
            bad_range.append(i)
        epochs_out.append(ep)
    if bad_range:
        return _fallback("invalid", bad_range)

    conventions: list[str] = []
    if any(k == "ymd" for k in kinds):
        conventions.append("ymd")
    if local_indices:
        conventions.append("dmy" if all_dmy else "mdy")

    return {
        "t": epochs_out,
        "status": "date",
        "affected_rows": [],
        "reason": None,
        "date_conventions": conventions,
    }


@jasp.step(cache="auto")
def prepare_time_series_step(
    sub: jasp.DatasetView,
    dependent: str,
    time_col: str,
    do_filter: bool,
    filter_by: Literal["row", "time", "date"],
    row_start_raw: Any,
    row_end_raw: Any,
    time_start_raw: Any,
    time_end_raw: Any,
    date_start_raw: str,
    date_end_raw: str,
    covariates: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Prepare, stably sort, and filter the time series matching `.tsPrepareData`.

    Returns both the filtered series (`y`, `t`, `row_nums`, `base_rids`, `order_indices`,
    `cov_matrix`) AND the full time-ordered raw arrays (`raw_order_indices`, `raw_cov_matrix`,
    `raw_row_nums`, `raw_base_rids`, `n_raw`) so ARIMA covariate forecasting and `output_column`
    saving align exactly with the ordered raw dataset.
    """
    df = sub.to_polars(include_row_id=True)
    n = df.height
    if n == 0:
        return {"empty": True, "notes": [], "error": None}

    dep_meta = sub.column_meta(dependent)
    y_series = series_to_numeric_float(df.get_column(dependent), dep_meta)
    y_list = [math.nan if v is None else float(v) for v in y_series.to_list()]
    row_nums = [int(r) + 1 for r in df.get_column("__row_id").to_list()]
    base_rids = [int(r) for r in df.get_column("__row_id").to_list()]
    orig_positions = list(range(n))

    cov_cols_raw: list[list[float]] = []
    for c in covariates:
        c_meta = sub.column_meta(c)
        cs = series_to_numeric_float(df.get_column(c), c_meta)
        cov_cols_raw.append([math.nan if v is None else float(v) for v in cs.to_list()])

    notes: list[dict[str, str]] = []
    time_fallback = False
    is_date = False

    if time_col:
        t_series = df.get_column(time_col)
        interp = interpret_time_values(t_series.to_list(), dtype=t_series.dtype)
    else:
        interp = {
            "t": [float(i + 1) for i in range(n)],
            "status": "row",
            "affected_rows": [],
            "reason": None,
            "date_conventions": [],
        }

    t_vals: list[float] = list(interp["t"])
    status = interp["status"]

    if status in ("invalid", "ambiguous"):
        time_fallback = True
        reason = interp["reason"]
        if reason == "yearMonth":
            msg = (
                "Warning: Time could represent decimal numbers or year.month dates, giving conflicting orders or ties. "
                "Time was ignored, and the analysis used spreadsheet row order. Use a numeric (Scale) variable for "
                "decimal indices, or dates in year-month-day order (YYYY-MM-DD). Leave Time empty to use spreadsheet row order."
            )
        elif reason == "missing":
            msg = (
                "Warning: Time contains missing or non-finite values. Time was ignored, and the analysis used spreadsheet "
                "row order. Select a complete numeric variable or one containing complete, unambiguous dates, or leave "
                "Time empty to use spreadsheet row order."
            )
        elif reason == "inconsistent":
            msg = (
                "Warning: Time contains inconsistent day/month ordering. Time was ignored, and the analysis used "
                "spreadsheet row order. Use dates in year-month-day order (YYYY-MM-DD), for example 2020-10-01 for "
                "1 October 2020, or leave Time empty to use spreadsheet row order."
            )
        elif status == "ambiguous":
            msg = (
                "Warning: The date format in Time is ambiguous. Time was ignored, and the analysis used spreadsheet "
                "row order. Use dates in year-month-day order (YYYY-MM-DD), for example 2020-10-01 for 1 October 2020, "
                "or leave Time empty to use spreadsheet row order."
            )
        else:
            msg = (
                "Warning: The selected Time variable contains values that cannot be interpreted as numbers or dates. "
                "Time was ignored, and the analysis used spreadsheet row order. Select a numeric variable or one "
                "containing unambiguous dates, or leave Time empty to use spreadsheet row order."
            )
        affected = interp["affected_rows"]
        if affected and len(affected) < n:
            sample_rows = ", ".join(str(row_nums[i]) for i in affected[:5])
            msg = f"{msg} Affected spreadsheet rows (first few): {sample_rows}."
        notes.append({"id": "time_warning", "title": "Warning: Time ignored", "level": "warning", "text": msg})
    elif status in ("numeric", "date"):
        is_date = status == "date"
        convs = interp["date_conventions"]
        if convs:
            desc_map = {
                "ymd": "year-month-day (YYYY-MM-DD), for example 2020-01-10 as 10 January 2020",
                "dmy": "day-month-year (DD-MM-YYYY), for example 10-01-2020 as 10 January 2020",
                "mdy": "month-day-year (MM-DD-YYYY), for example 01-10-2020 as 10 January 2020",
            }
            desc_txt = "; ".join(desc_map[c] for c in convs if c in desc_map)
            note_txt = (
                f"Time was interpreted in {desc_txt}."
                if len(convs) == 1
                else f"Dates in Time were interpreted using these date orders: {desc_txt}."
            )
            notes.append({"id": "time_interpretation", "title": "Date interpretation", "level": "info", "text": note_txt})

        if len(set(t_vals)) < len(t_vals):
            notes.append(
                {
                    "id": "time_ties",
                    "title": "Repeated time values",
                    "level": "info",
                    "text": (
                        "Time contains repeated values. Spreadsheet row order is retained within tied values. "
                        "Tied observations are analysed as successive steps in that order."
                    ),
                }
            )

        is_unsorted = any(t_vals[i] > t_vals[i + 1] for i in range(n - 1))
        if is_unsorted:
            order = sorted(range(n), key=lambda k: (t_vals[k], k))
            t_vals = [t_vals[k] for k in order]
            y_list = [y_list[k] for k in order]
            row_nums = [row_nums[k] for k in order]
            base_rids = [base_rids[k] for k in order]
            orig_positions = [orig_positions[k] for k in order]
            cov_cols_raw = [[col[k] for k in order] for col in cov_cols_raw]
            notes.append(
                {
                    "id": "time_sorting",
                    "title": "Time ordering",
                    "level": "info",
                    "text": "Observations were sorted by Time for this analysis.",
                }
            )

    raw_row_nums = list(row_nums)
    raw_base_rids = list(base_rids)
    raw_orig_positions = list(orig_positions)
    raw_cov_cols = [list(col) for col in cov_cols_raw]

    # Filtering
    selected_raw_indices = list(range(n))
    if do_filter:
        end_exclusive = False
        if filter_by == "row":
            f_vals = [float(r) for r in row_nums]
            r_start_u = unwrap_component_scalar(row_start_raw)
            r_end_u = unwrap_component_scalar(row_end_raw)
            if r_start_u is None or r_start_u == "":
                start_v = min(f_vals)
            else:
                try:
                    start_v = float(r_start_u)
                except (TypeError, ValueError):
                    return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
            if r_end_u is None or r_end_u == "":
                end_v = max(f_vals)
            else:
                try:
                    end_v = float(r_end_u)
                except (TypeError, ValueError):
                    return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
        else:
            if time_fallback or not time_col:
                return {
                    "empty": True,
                    "notes": notes,
                    "error": (
                        "Filtering by Time requires a usable numeric or date variable assigned to Time. "
                        "Select an appropriate Time variable, choose Row number to filter spreadsheet rows, "
                        "or disable filtering."
                    ),
                }
            f_vals = t_vals
            if filter_by == "time":
                if is_date:
                    return {
                        "empty": True,
                        "notes": notes,
                        "error": (
                            "The selected Time variable contains dates. Choose Date to filter it, "
                            "or assign a numeric variable to Time."
                        ),
                    }
                ts_u = unwrap_component_scalar(time_start_raw)
                te_u = unwrap_component_scalar(time_end_raw)
                if ts_u is None or ts_u == "":
                    start_v = min(f_vals)
                else:
                    try:
                        start_v = float(ts_u)
                    except (TypeError, ValueError):
                        return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
                if te_u is None or te_u == "":
                    end_v = max(f_vals)
                else:
                    try:
                        end_v = float(te_u)
                    except (TypeError, ValueError):
                        return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
            else:  # date
                if not is_date:
                    return {
                        "empty": True,
                        "notes": notes,
                        "error": "Assign a date variable to Time, or choose Time index to filter the selected numeric variable.",
                    }
                start_v = min(f_vals)
                end_v = max(f_vals)
                ds = date_start_raw.strip()
                de = date_end_raw.strip()
                if ds:
                    p_s = interpret_time_values([ds])
                    if p_s["status"] != "date" or len(p_s["t"]) != 1:
                        return {
                            "empty": True,
                            "notes": notes,
                            "error": (
                                "Enter Start in year-month-day order (YYYY-MM-DD), for example 2020-10-01 for "
                                "1 October 2020. For a specific time, use YYYY-MM-DD HH:MM:SS."
                            ),
                        }
                    start_v = float(p_s["t"][0])
                if de:
                    p_e = interpret_time_values([de])
                    if p_e["status"] != "date" or len(p_e["t"]) != 1:
                        return {
                            "empty": True,
                            "notes": notes,
                            "error": (
                                "Enter End in year-month-day order (YYYY-MM-DD), for example 2020-10-01 for "
                                "1 October 2020. For a specific time, use YYYY-MM-DD HH:MM:SS."
                            ),
                        }
                    end_v = float(p_e["t"][0])
                    end_exclusive = not bool(re.search(r"[T ]", de))
                    if end_exclusive:
                        end_v += 86400.0

        if not (math.isfinite(start_v) and math.isfinite(end_v)):
            return {"empty": True, "notes": notes, "error": "Filter limits must be valid, finite values."}
        if end_v < start_v or (end_exclusive and end_v == start_v):
            return {
                "empty": True,
                "notes": notes,
                "error": "The 'End' value of the filter should be larger/later than the 'Start' value.",
            }

        sel_idx = [
            i
            for i, fv in enumerate(f_vals)
            if (fv >= start_v and (fv < end_v if end_exclusive else fv <= end_v))
        ]
        if not sel_idx:
            if filter_by == "time":
                err = (
                    f"No observations have Time values between {start_v:g} and {end_v:g}. "
                    f"The selected Time variable ranges from {min(f_vals):g} to {max(f_vals):g}. "
                    "Adjust the limits, or choose Row number to filter spreadsheet rows."
                )
            elif filter_by == "date":
                err = (
                    "No observations have dates within the selected range. "
                    f"The selected Time variable ranges from {epoch_to_display_utc(min(f_vals))} to "
                    f"{epoch_to_display_utc(max(f_vals))} (UTC). "
                    "Adjust the date limits, or choose Row number to filter spreadsheet rows."
                )
            else:
                err = "The selected filter contains no observations. Adjust the filter limits."
            return {"empty": True, "notes": notes, "error": err}

        if (
            filter_by == "row"
            and time_col
            and (not time_fallback)
            and any((sel_idx[j + 1] - sel_idx[j]) != 1 for j in range(len(sel_idx) - 1))
        ):
            notes.append(
                {
                    "id": "time_filter_warning",
                    "title": "Warning: Filtering",
                    "level": "warning",
                    "text": (
                        "Warning: The selected spreadsheet rows skip observations within Time order. "
                        "The selected observations are analysed as successive steps. "
                        "Use a Time or date filter to select a continuous block in Time order."
                    ),
                }
            )

        selected_raw_indices = sel_idx
        t_vals = [t_vals[i] for i in sel_idx]
        y_list = [y_list[i] for i in sel_idx]
        row_nums = [row_nums[i] for i in sel_idx]
        base_rids = [base_rids[i] for i in sel_idx]
        orig_positions = [orig_positions[i] for i in sel_idx]
        cov_cols_raw = [[col[i] for i in sel_idx] for col in cov_cols_raw]

    return {
        "empty": len(y_list) == 0,
        "error": None,
        "notes": notes,
        "y": y_list,
        "t": t_vals,
        "is_date": is_date,
        "time_valid": bool(time_col and not time_fallback),
        "row_nums": row_nums,
        "base_rids": base_rids,
        "orig_positions": orig_positions,
        "cov_cols": cov_cols_raw,
        "raw_row_nums": raw_row_nums,
        "raw_base_rids": raw_base_rids,
        "raw_orig_positions": raw_orig_positions,
        "raw_cov_cols": raw_cov_cols,
        "selected_raw_indices": selected_raw_indices,
        "n_raw": n,
    }


# ── Complete Series Policy & Exact ACF / PACF / Bartlett Formulas ────────────


def complete_series(
    y: np.ndarray,
    missing_values: Literal["listwise", "longest"] = "listwise",
) -> dict[str, Any]:
    """Select complete calculation input matching `.tsCompleteSeries`."""
    arr = np.asarray(y, dtype=np.float64)
    n_total = len(arr)
    if bool(np.any(np.isinf(arr))):
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The series contains infinite values. Resolve these values before calculating this output.",
            "note": None,
        }
    obs_mask = ~np.isnan(arr)
    obs_idx = np.flatnonzero(obs_mask)
    if len(obs_idx) == 0:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected series contains no observed values.",
            "note": None,
        }

    if len(obs_idx) == n_total:
        indices = list(range(n_total))
    elif missing_values == "listwise":
        indices = obs_idx.tolist()
    else:
        best_start, best_len = 0, 0
        cur_start, cur_len = 0, 0
        for i, ok in enumerate(obs_mask.tolist()):
            if ok:
                if cur_len == 0:
                    cur_start = i
                cur_len += 1
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
            else:
                cur_len = 0
        indices = list(range(best_start, best_start + best_len))

    if len(indices) < 2:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected observations contain fewer than two values. Select a range with more observed values.",
            "note": None,
        }
    vals = arr[indices]
    if bool(np.all(vals == vals[0])) or float(np.ptp(vals)) == 0.0:
        return {
            "y": np.array([], dtype=np.float64),
            "indices": [],
            "error": "The selected observations contain no variation. This calculation requires varying observations.",
            "note": None,
        }

    note: str | None = None
    if len(indices) != n_total:
        if missing_values == "listwise":
            note = (
                f"Missing observations were omitted for this calculation ({len(indices)} of {n_total} "
                "observations retained), so the remaining observations are treated as consecutive time steps "
                "and any internal gaps are ignored."
            )
        else:
            note = (
                f"This calculation uses {len(indices)} of {n_total} observation steps: "
                f"steps {indices[0] + 1} to {indices[-1] + 1} in analysis order. "
                "The data and saved values are unchanged."
            )
    return {"y": vals, "indices": indices, "error": None, "note": note}


def compute_sample_acf(y: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact sample autocorrelation matching R `stats::acf(y, plot=FALSE, lag.max=max_lag)`."""
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    eff_lag = min(max(1, int(max_lag)), n - 1)
    d = arr - safe_mean(arr)
    scale = float(np.max(np.abs(d)))
    if scale == 0.0 or not math.isfinite(scale):
        return (np.arange(eff_lag + 1, dtype=np.int64), np.full(eff_lag + 1, np.nan))
    ds = d / scale
    c0 = float(np.dot(ds, ds))
    if c0 <= 0.0 or not math.isfinite(c0):
        return (np.arange(eff_lag + 1, dtype=np.int64), np.full(eff_lag + 1, np.nan))
    r = np.empty(eff_lag + 1, dtype=np.float64)
    r[0] = 1.0
    for k in range(1, eff_lag + 1):
        r[k] = float(np.dot(ds[: n - k], ds[k:])) / c0
    return (np.arange(eff_lag + 1, dtype=np.int64), r)


def compute_sample_pacf(y: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Yule-Walker / Durbin-Levinson PACF matching R `stats::pacf(y, plot=FALSE, lag.max=max_lag)`."""
    _, r_all = compute_sample_acf(y, max_lag)
    eff_lag = len(r_all) - 1
    if eff_lag < 1 or not bool(np.all(np.isfinite(r_all))):
        return (np.arange(1, eff_lag + 1, dtype=np.int64), np.full(max(0, eff_lag), np.nan))

    r = r_all[1:]
    pacf = np.empty(eff_lag, dtype=np.float64)
    phi_prev = np.zeros(eff_lag, dtype=np.float64)

    for k in range(eff_lag):
        if k == 0:
            pacf[0] = r[0]
            phi_prev[0] = r[0]
        else:
            num = r[k] - float(np.dot(phi_prev[:k], r[k - 1 :: -1]))
            den = 1.0 - float(np.dot(phi_prev[:k], r[:k]))
            if abs(den) < 1e-15:
                pacf[k:] = np.nan
                break
            phi_kk = num / den
            pacf[k] = phi_kk
            phi_new = phi_prev[:k] - phi_kk * phi_prev[k - 1 :: -1]
            phi_prev[:k] = phi_new
            phi_prev[k] = phi_kk
    return (np.arange(1, eff_lag + 1, dtype=np.int64), pacf)


def compute_acf_bartlett_bounds(r_pos: np.ndarray, n: int, ci_level: float = 0.95) -> np.ndarray:
    """Exact Bartlett MA(k-1) half-widths matching R `plot.acf(ci.type='ma')`."""
    r_arr = np.asarray(r_pos, dtype=np.float64)
    if len(r_arr) == 0:
        return np.array([], dtype=np.float64)
    z = float(sp_stats.norm.ppf(0.5 + 0.5 * ci_level))
    prec_sq = np.concatenate([[0.0], np.cumsum(r_arr[:-1] ** 2)])
    return z * np.sqrt((1.0 + 2.0 * prec_sq) / float(n))


# ── Shared Theme-Free Vega-Lite v6 Plot Builders ─────────────────────────────


def _semantic_axis_kwargs(meta: dict[str, Any] | None, title: str) -> tuple[dict[str, Any], str]:
    if not meta:
        return ({}, title)
    sem = meta.get("semantic")
    dt_tag = meta.get("data_type")
    if sem in ("currency", "percent", "unit", "fixed", "scientific") or dt_tag in ("duration", "time"):
        ax = jg.vl_axis_format_for_meta(meta, title=title)
        eff_title = str(ax.pop("title", None) or title)
        return (ax, eff_title)
    return ({}, title)


def _tooltip_format_for_meta(meta: dict[str, Any] | None) -> str:
    if not meta:
        return ".3f"
    sem = meta.get("semantic")
    if sem == "percent":
        dec = meta.get("decimals")
        return f".{dec if isinstance(dec, int) and dec >= 0 else 1}%"
    if sem == "currency":
        dec = meta.get("decimals")
        if isinstance(dec, int) and dec >= 0:
            return f",.{dec}f"
        cc = str(meta.get("currency_code") or "").upper()
        return ",.0f" if cc in ("JPY", "KRW", "CLP", "ISK", "VND") else ",.2f"
    return ".3f"


def time_axis_encoding(
    field: str,
    title: str,
    is_date: bool,
    time_meta: dict[str, Any] | None = None,
) -> tuple[alt.X, alt.Tooltip]:
    """Return consistent `(alt.X, alt.Tooltip)` for temporal or numeric time axes."""
    is_native_temporal = bool(
        is_date and time_meta and jg.vl_type_for_column(time_meta) == "temporal"
    )
    if is_native_temporal:
        return (
            jg.temporal_x_encoding(field, title=title, meta=time_meta),
            jg.temporal_tooltip(field, title=title, meta=time_meta),
        )
    if is_date:
        return (alt.X(f"{field}:T", title=title), alt.Tooltip(f"{field}:T", title=title))
    return (
        alt.X(f"{field}:Q", title=title, scale=alt.Scale(zero=False)),
        alt.Tooltip(f"{field}:Q", format=".3f", title=title),
    )


@jasp.step(cache="auto")
def build_ts_plot_step(
    y_list: list[float],
    t_list: list[float],
    base_rids: list[int],
    is_date: bool,
    y_label: str,
    x_label: str,
    plot_type: Literal["points", "line", "both"],
    distribution: Literal["density", "histogram", "none"],
    width: int = 620,
    height: int = 320,
    time_meta: dict[str, Any] | None = None,
    dep_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build theme-free Vega-Lite v6 Time Series Plot with optional right marginal distribution."""
    y_arr = np.asarray(y_list, dtype=np.float64)
    finite_mask = np.isfinite(y_arr)
    if int(np.sum(finite_mask)) < 1:
        return {"error": f"No finite observations to plot for '{y_label}'."}

    # Preserve NA gaps in line segments by emitting `None` for non-finite y values on lines,
    # while emitting finite points with `_row_id` for brush/point selection.
    line_rows: list[dict[str, Any]] = []
    pt_rows: list[dict[str, Any]] = []
    for idx, (tv, yv, rid) in enumerate(zip(t_list, y_list, base_rids)):
        t_val: Any = epoch_to_iso_utc(tv) if is_date else float(tv)
        if math.isfinite(yv):
            line_rows.append({"step": idx, "t": t_val, "y": float(yv)})
            pt_rows.append({"_row_id": int(rid), "step": idx, "t": t_val, "y": float(yv)})
        else:
            line_rows.append({"step": idx, "t": t_val, "y": None})

    line_df = pl.DataFrame(line_rows, schema={"step": pl.Int64, "t": pl.String if is_date else pl.Float64, "y": pl.Float64})
    pt_df = pl.DataFrame(pt_rows)

    y_fin = y_arr[finite_mask]
    y_lo, y_hi = float(np.min(y_fin)), float(np.max(y_fin))
    y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    y_domain = [y_lo - y_pad, y_hi + y_pad]
    y_scale = alt.Scale(domain=y_domain, zero=False)

    x_enc, x_tt = time_axis_encoding("t", x_label, is_date, time_meta)
    y_ax_kw, y_eff_title = _semantic_axis_kwargs(dep_meta, y_label)
    y_tt_fmt = _tooltip_format_for_meta(dep_meta)
    y_enc = (
        alt.Y("y:Q", title=y_eff_title, scale=y_scale, axis=alt.Axis(**y_ax_kw))
        if y_ax_kw
        else alt.Y("y:Q", title=y_eff_title, scale=y_scale)
    )

    main_layers: list[alt.Chart] = []
    if plot_type in ("line", "both"):
        main_layers.append(
            alt.Chart(line_df)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(x=x_enc, y=y_enc, order=alt.Order("step:Q"))
        )
    if plot_type in ("points", "both"):
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        tt = [
            alt.Tooltip("_row_id:Q", title="Row"),
            x_tt,
            alt.Tooltip("y:Q", format=y_tt_fmt, title=y_eff_title),
        ]
        main_layers.append(
            alt.Chart(pt_df)
            .mark_circle(size=42, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                tooltip=tt,
            )
            .add_params(sel)
        )

    main_w = width - 110 if distribution != "none" else width
    main_chart = (
        alt.layer(*main_layers).properties(width=main_w, height=height)
        if len(main_layers) > 1
        else main_layers[0].properties(width=main_w, height=height)
    )

    if distribution == "none" or len(y_fin) < 2:
        return {"chart": main_chart, "width": width, "height": height}

    right_w = 96
    if distribution == "density" and float(np.ptp(y_fin)) > 0.0:
        yg, dg, _ = fft_gaussian_kde(y_fin, n_grid=128)
        dens_df = pl.DataFrame({"y": yg.tolist(), "d": dg.tolist()})
        area = (
            alt.Chart(dens_df)
            .mark_area(orient="horizontal", opacity=0.35, clip=True)
            .encode(
                x=alt.X("d:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y("y:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False), scale=y_scale),
            )
        )
        outline = (
            alt.Chart(dens_df)
            .mark_line(strokeWidth=1.5, clip=True)
            .encode(
                x=alt.X("d:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y("y:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False), scale=y_scale),
                order=alt.Order("y:Q"),
            )
        )
        right_panel = alt.layer(area, outline).properties(width=right_w, height=height)
    else:
        edges, _ = jg.histogram_bin_edges(y_fin, bin_width_type="sturges")
        cnts, _ = np.histogram(y_fin, bins=edges)
        hist_df = pl.DataFrame(
            {
                "b0": edges[:-1].tolist(),
                "b1": edges[1:].tolist(),
                "count": [int(c) for c in cnts.tolist()],
            }
        )
        right_panel = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.65, clip=True)
            .encode(
                x=alt.X("count:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y(
                    "b0:Q",
                    bin=alt.Bin(binned=True),
                    title=None,
                    axis=alt.Axis(labels=False, ticks=False, grid=False),
                    scale=y_scale,
                ),
                y2="b1:Q",
            )
            .properties(width=right_w, height=height)
        )

    combined = alt.hconcat(main_chart, right_panel, spacing=6).resolve_scale(y="shared")
    return {"chart": combined, "width": width, "height": height}


@jasp.step(cache="auto")
def build_acf_pacf_step(
    y_list: list[float],
    kind: Literal["ACF", "PACF"],
    max_lag: int,
    zero_lag: bool,
    show_ci: bool,
    ci_level: float,
    ci_type: Literal["whiteNoise", "movingAverage"],
    missing_values: Literal["listwise", "longest"],
    width: int = 480,
    height: int = 320,
) -> dict[str, Any]:
    """Compute ACF or PACF values, confidence bands, and theme-free Vega-Lite v6 stem plot."""
    prep = complete_series(np.asarray(y_list, dtype=np.float64), missing_values=missing_values)
    if prep["error"] is not None:
        return {"error": prep["error"], "note": None}

    y = prep["y"]
    n_used = len(y)
    if kind == "ACF":
        lags_all, vals_all = compute_sample_acf(y, max_lag)
        if not bool(np.all(np.isfinite(vals_all))):
            return {
                "error": (
                    "Autocorrelation could not be calculated for the selected observations. "
                    "Select a longer complete range with varying values."
                ),
                "note": None,
            }
        pos_mask = lags_all > 0
        pos_lags = lags_all[pos_mask]
        pos_vals = vals_all[pos_mask]
        if zero_lag:
            lags, vals = lags_all, vals_all
        else:
            lags, vals = pos_lags, pos_vals
    else:
        lags, vals = compute_sample_pacf(y, max_lag)
        if len(vals) == 0 or not bool(np.all(np.isfinite(vals))):
            return {
                "error": (
                    "Autocorrelation could not be calculated for the selected observations. "
                    "Select a longer complete range with varying values."
                ),
                "note": None,
            }
        pos_lags, pos_vals = lags, vals

    eff_ci_type = "whiteNoise" if kind == "PACF" else ci_type
    band_lags: list[float] = []
    band_upper: list[float] = []
    band_lower: list[float] = []
    if show_ci and len(lags) > 0:
        if eff_ci_type == "whiteNoise":
            bound = float(sp_stats.norm.ppf(0.5 + 0.5 * ci_level)) / math.sqrt(float(n_used))
            band_lags = [float(lg) for lg in lags.tolist()]
            band_upper = [bound] * len(band_lags)
            band_lower = [-bound] * len(band_lags)
        else:
            se_pos = compute_acf_bartlett_bounds(pos_vals, n_used, ci_level)
            band_lags = [float(lg) for lg in pos_lags.tolist()]
            band_upper = se_pos.tolist()
            band_lower = (-se_pos).tolist()

    stem_df = pl.DataFrame(
        {
            "lag": [int(lg) for lg in lags.tolist()],
            "val": [float(v) for v in vals.tolist()],
            "zero": [0.0] * len(lags),
        }
    )

    x_min = float(min(lags)) - 0.4
    x_max = float(max(lags)) + 0.4
    all_y = list(vals.tolist()) + band_upper + band_lower + [0.0]
    y_lo = min(-0.1, float(min(all_y)) - 0.05)
    y_hi = max(0.1, float(max(all_y)) + 0.05)

    int_ticks = [int(lg) for lg in lags.tolist()]
    if len(int_ticks) > 15:
        step = max(1, int(math.ceil(len(int_ticks) / 10.0)))
        int_ticks = int_ticks[::step]

    x_axis = alt.Axis(values=int_ticks, format="d", title="Lag")
    x_scale = alt.Scale(domain=[x_min, x_max], zero=False)
    y_scale = alt.Scale(domain=[y_lo, y_hi], zero=False)

    layers: list[alt.Chart] = []
    if show_ci and band_lags:
        if len(band_lags) == 1:
            b_df = pl.DataFrame(
                {
                    "lag": [band_lags[0] - 0.35, band_lags[0] + 0.35],
                    "lower": [band_lower[0], band_lower[0]],
                    "upper": [band_upper[0], band_upper[0]],
                }
            )
        else:
            b_df = pl.DataFrame({"lag": band_lags, "lower": band_lower, "upper": band_upper})
        layers.append(
            alt.Chart(b_df)
            .mark_area(opacity=0.18, clip=True)
            .encode(
                x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
                y=alt.Y("lower:Q", scale=y_scale, title=kind),
                y2="upper:Q",
            )
        )
        layers.append(
            alt.Chart(b_df)
            .mark_line(strokeDash=[4, 3], strokeWidth=1.0, opacity=0.65, clip=True)
            .encode(
                x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
                y=alt.Y("upper:Q", scale=y_scale, title=kind),
            )
        )
        layers.append(
            alt.Chart(b_df)
            .mark_line(strokeDash=[4, 3], strokeWidth=1.0, opacity=0.65, clip=True)
            .encode(
                x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
                y=alt.Y("lower:Q", scale=y_scale, title=kind),
            )
        )

    zero_df = pl.DataFrame({"y0": [0.0]})
    layers.append(
        alt.Chart(zero_df)
        .mark_rule(opacity=0.5, strokeWidth=1.0, clip=True)
        .encode(y=alt.Y("y0:Q", scale=y_scale, title=kind))
    )

    layers.append(
        alt.Chart(stem_df)
        .mark_rule(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
            y=alt.Y("zero:Q", scale=y_scale, title=kind),
            y2="val:Q",
            tooltip=[
                alt.Tooltip("lag:Q", format="d", title="Lag"),
                alt.Tooltip("val:Q", format=".4f", title=kind),
            ],
        )
    )
    layers.append(
        alt.Chart(stem_df)
        .mark_circle(size=36, clip=True)
        .encode(
            x=alt.X("lag:Q", axis=x_axis, scale=x_scale, title="Lag"),
            y=alt.Y("val:Q", scale=y_scale, title=kind),
            tooltip=[
                alt.Tooltip("lag:Q", format="d", title="Lag"),
                alt.Tooltip("val:Q", format=".4f", title=kind),
            ],
        )
    )

    chart = alt.layer(*layers).properties(width=width, height=height)
    return {
        "chart": chart,
        "note": prep["note"],
        "lags": [int(lg) for lg in lags.tolist()],
        "values": [float(v) for v in vals.tolist()],
        "band_lags": band_lags,
        "band_upper": band_upper,
        "band_lower": band_lower,
        "width": width,
        "height": height,
    }
