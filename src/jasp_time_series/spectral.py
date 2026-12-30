"""Spectral Analysis (`SpectralTimeSeries`) for `jaspTimeSeriesNeo`.

Exact pure-Python/NumPy port of R `stats::spec.pgram`, `stats::kernel` (Daniell & Modified Daniell),
`stats::spec.taper`, `stats::nextn`, and `jaspTimeSeries::SpectralTimeSeriesInternal`.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp

from ._common import (
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    complete_series,
    extract_qml_types,
    prepare_time_series_step,
    unwrap_component_scalar,
    unwrap_jasp_float,
    unwrap_qml,
)


# ── Options Model (1:1 parity with SpectralTimeSeries.qml) ───────────────────


class SpectralTimeSeriesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    time: str = ""
    time_types: list[str] = Field(default_factory=list, alias="time.types")

    na_action: Literal["listwise", "longest"] = Field(default="listwise", alias="naAction")
    kernel: bool = False
    kernel_method: Literal["daniell", "modified.daniell"] = Field(
        default="daniell", alias="kernelMethod"
    )
    kernel_term: list[dict[str, Any]] = Field(
        default_factory=lambda: [{"kernelDimension": 1}], alias="kernelTerm"
    )
    # Child control name inside ComponentsList rowComponent (for strict QML audit)
    kernel_dimension: int = Field(default=1, ge=1, alias="kernelDimension")
    taper: float = Field(default=0.0, ge=0.0, le=0.5)

    # Filtering
    filter: bool = False
    filter_by: Literal["row", "time", "date"] = Field(default="row", alias="filterBy")
    row_start: Any = Field(default=1, alias="rowStart")
    row_end: Any = Field(default=100, alias="rowEnd")
    time_start: Any = Field(default=1.0, alias="timeStart")
    time_end: Any = Field(default=100.0, alias="timeEnd")
    date_start: str = Field(default="", alias="dateStart")
    date_end: str = Field(default="", alias="dateEnd")

    # Noise reference lines
    white_noise: bool = Field(default=False, alias="whiteNoise")
    pink_noise: bool = Field(default=False, alias="pinkNoise")
    brown_noise: bool = Field(default=False, alias="brownNoise")

    # Preprocessing
    detrend: bool = False
    demean: bool = False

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

    @field_validator("dependent", "time", "date_start", "date_end", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("taper", mode="before")
    @classmethod
    def _v_taper(cls, v: Any) -> float:
        return max(0.0, min(0.5, coerce_float(v, default=0.0)))

    @field_validator("kernel_dimension", mode="before")
    @classmethod
    def _v_kdim(cls, v: Any) -> int:
        return max(1, coerce_int(v, default=1))

    @field_validator("kernel_term", mode="before")
    @classmethod
    def _v_kterm(cls, v: Any) -> list[dict[str, Any]]:
        u = unwrap_qml(v)
        if not isinstance(u, list) or len(u) == 0:
            return [{"kernelDimension": 1}]
        out: list[dict[str, Any]] = []
        for item in u:
            if isinstance(item, dict):
                dim = max(1, coerce_int(item.get("kernelDimension", 1), default=1))
                out.append({"kernelDimension": dim})
            else:
                dim = max(1, coerce_int(unwrap_component_scalar(item), default=1))
                out.append({"kernelDimension": dim})
        return out or [{"kernelDimension": 1}]


# ── Exact Port of R `stats::nextn`, `stats::kernel`, `stats::spec.pgram` ─────


def nextn(n: int, factors: tuple[int, ...] = (2, 3, 5)) -> int:
    """Exact port of R `stats::nextn(n, factors = c(2, 3, 5))`."""
    if n <= 1:
        return 1
    cand = int(n)
    while True:
        x = cand
        for f in factors:
            while x % f == 0:
                x //= f
        if x == 1:
            return cand
        cand += 1


def _single_kernel_half(method: Literal["daniell", "modified.daniell"], m: int) -> np.ndarray:
    """Return symmetric kernel half-weights `k[0..m]` matching R `stats::kernel`."""
    if m < 0:
        raise ValueError("Kernel dimension m must be non-negative.")
    if m == 0:
        return np.array([1.0], dtype=np.float64)
    if method == "daniell":
        return np.full(m + 1, 1.0 / float(2 * m + 1), dtype=np.float64)
    # modified.daniell: k[0..m-1] = 1/(2m), k[m] = 0.5/(2m)
    half = np.full(m + 1, 1.0 / float(2 * m), dtype=np.float64)
    half[m] = 0.5 / float(2 * m)
    return half


def _kernel_full(half: np.ndarray) -> np.ndarray:
    """Expand `k[0..m]` to full symmetric vector `k[-m..m]`."""
    if len(half) <= 1:
        return half.copy()
    return np.concatenate([half[:0:-1], half])


def build_ts_kernel(
    method: Literal["daniell", "modified.daniell"],
    dims: Sequence[int],
) -> np.ndarray:
    """Convolve multiple Daniell / Modified Daniell kernels matching R `stats::kernel(method, dims)`.

    Returns half-weights `k[0..m_total]`.
    """
    if not dims:
        return np.array([1.0], dtype=np.float64)
    full = _kernel_full(_single_kernel_half(method, int(dims[0])))
    for d in dims[1:]:
        full = np.convolve(full, _kernel_full(_single_kernel_half(method, int(d))))
    m = len(full) // 2
    return full[m:]


def kernel_bandwidth(half: np.ndarray) -> float:
    """Exact port of R `stats::bandwidth.kernel`: `sqrt(sum((1/12 + i^2) * k[i]))` over `-m..m`."""
    m = len(half) - 1
    full = _kernel_full(half)
    idx = np.arange(-m, m + 1, dtype=np.float64)
    return float(math.sqrt(float(np.sum((1.0 / 12.0 + idx * idx) * full))))


def kernel_df(half: np.ndarray) -> float:
    """Exact port of R `stats::df.kernel`: `2 / sum(k[-m..m]^2)`."""
    full = _kernel_full(half)
    return float(2.0 / float(np.sum(full * full)))


def apply_circular_kernel(x: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Exact port of R `stats::kernapply.vector(x, k, circular = TRUE)`."""
    m = len(half) - 1
    n = len(x)
    if n <= 2 * m:
        raise ValueError("Series length (after padding) is shorter than kernel span.")
    if m == 0:
        return x.copy()
    w = np.zeros(n, dtype=np.float64)
    w[: m + 1] = half
    # R: c(k[0:m], rep(0, n - 2*m - 1), k[-m:-1]); since k is symmetric, k[-m:-1] == half[m:0:-1]
    w[n - m :] = half[m:0:-1]
    y = np.fft.ifft(np.fft.fft(x) * np.fft.fft(w)).real
    return y


def spec_taper(x: np.ndarray, p: float = 0.1) -> np.ndarray:
    """Exact port of R `stats::spec.taper(x, p)`."""
    if p < 0.0 or p > 0.5:
        raise ValueError("'taper' must be between 0 and 0.5")
    arr = np.asarray(x, dtype=np.float64).copy()
    n = len(arr)
    m = int(math.floor(n * p))
    if m == 0:
        return arr
    seq = np.arange(1, 2 * m, 2, dtype=np.float64)
    w = 0.5 * (1.0 - np.cos(math.pi * seq / float(2 * m)))
    weights = np.ones(n, dtype=np.float64)
    weights[:m] = w
    weights[n - m :] = w[::-1]
    return arr * weights


def spec_pgram(
    x: np.ndarray,
    *,
    kernel_method: Literal["daniell", "modified.daniell"] | None = None,
    kernel_dims: Sequence[int] | None = None,
    taper: float = 0.0,
    pad: float = 0.0,
    fast: bool = True,
    demean: bool = False,
    detrend: bool = False,
    xfreq: float = 1.0,
) -> dict[str, Any]:
    """Exact port of R `stats::spec.pgram` for univariate series."""
    arr = np.asarray(x, dtype=np.float64).copy()
    n0 = len(arr)
    n = n0
    if n < 2 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("Spectral analysis requires at least 2 finite observations.")

    if detrend:
        t = np.arange(1, n + 1, dtype=np.float64) - 0.5 * float(n + 1)
        sumt2 = float(n) * (float(n) * float(n) - 1.0) / 12.0
        arr = arr - float(np.mean(arr)) - (float(np.dot(arr, t)) / sumt2) * t
    elif demean:
        arr = arr - float(np.mean(arr))

    arr = spec_taper(arr, taper)
    u2 = 1.0 - (5.0 / 8.0) * taper * 2.0
    u4 = 1.0 - (93.0 / 128.0) * taper * 2.0

    if pad > 0.0:
        n_pad = int(round(n * pad))
        arr = np.concatenate([arr, np.zeros(n_pad, dtype=np.float64)])
        n = len(arr)

    new_n = nextn(n) if fast else n
    if new_n > n:
        arr = np.concatenate([arr, np.zeros(new_n - n, dtype=np.float64)])
        n = new_n

    n_spec = n // 2
    freq = np.arange(1, n_spec + 1, dtype=np.float64) * (xfreq / float(n))
    xfft = np.fft.fft(arr)
    pgram = (xfft * np.conj(xfft)).real / (float(n0) * xfreq)
    pgram[0] = 0.5 * (pgram[1] + pgram[n - 1])

    if kernel_method is not None and kernel_dims:
        k_half = build_ts_kernel(kernel_method, kernel_dims)
        pgram = apply_circular_kernel(pgram, k_half)
        df = kernel_df(k_half)
        bw = kernel_bandwidth(k_half)
    else:
        df = 2.0
        bw = math.sqrt(1.0 / 12.0)

    df = df / (u4 / (u2 * u2))
    df = df * (float(n0) / float(n))
    bw = bw * xfreq / float(n)
    spec = pgram[1 : n_spec + 1] / u2

    return {
        "freq": freq,
        "spec": spec,
        "bandwidth": float(bw),
        "df": float(df),
        "n_used": int(n),
        "orig_n": int(n0),
    }


# ── Cached Steps & Vega-Lite v6 PSD Plot ─────────────────────────────────────


@jasp.step(cache="auto")
def compute_spectral_step(
    y_list: list[float],
    na_action: Literal["listwise", "longest"],
    use_kernel: bool,
    kernel_method: Literal["daniell", "modified.daniell"],
    kernel_dims: tuple[int, ...],
    taper: float,
    demean: bool,
    detrend: bool,
) -> dict[str, Any]:
    """Compute exact periodogram & bandwidth via `spec_pgram`."""
    prep = complete_series(np.asarray(y_list, dtype=np.float64), missing_values=na_action)
    if prep["error"] is not None:
        return {"error": prep["error"], "note": None}

    try:
        res = spec_pgram(
            prep["y"],
            kernel_method=kernel_method if use_kernel else None,
            kernel_dims=kernel_dims if use_kernel else None,
            taper=taper,
            demean=demean,
            detrend=detrend,
        )
    except Exception:
        return {"error": "The spectral analysis failed.", "note": prep["note"]}

    if not (
        bool(np.all(np.isfinite(res["freq"])))
        and bool(np.all(np.isfinite(res["spec"])))
        and math.isfinite(res["bandwidth"])
    ):
        return {"error": "The spectral analysis failed.", "note": prep["note"]}

    return {
        "error": None,
        "note": prep["note"],
        "freq": res["freq"].tolist(),
        "spec": res["spec"].tolist(),
        "bandwidth": res["bandwidth"],
        "df": res["df"],
        "n_used": res["n_used"],
    }


@jasp.step(cache="auto")
def build_psd_plot_step(
    freq_list: list[float],
    spec_list: list[float],
    show_white: bool,
    show_pink: bool,
    show_brown: bool,
    width: int = 560,
    height: int = 340,
) -> dict[str, Any]:
    """Build theme-free Vega-Lite v6 log-log Power Spectral Density plot with optional noise shape overlays."""
    freq = np.asarray(freq_list, dtype=np.float64)
    spec = np.asarray(spec_list, dtype=np.float64)
    if len(freq) == 0 or bool(np.any(freq <= 0.0)) or bool(np.any(spec <= 0.0)):
        return {
            "error": (
                "The selected spectrum contains zero or invalid values and cannot be plotted "
                "on a logarithmic scale."
            )
        }

    log_f = np.log(freq)
    log_s = np.log(spec)
    all_y = [log_s]

    rows: list[dict[str, Any]] = [
        {"log_freq": float(xf), "log_power": float(yp), "series": "Spectrum"}
        for xf, yp in zip(log_f.tolist(), log_s.tolist())
    ]

    noise_present = bool(show_white or show_pink or show_brown)
    if show_white:
        wy = np.zeros_like(log_f)
        all_y.append(wy)
        rows.extend(
            {"log_freq": float(xf), "log_power": float(yp), "series": "White noise"}
            for xf, yp in zip(log_f.tolist(), wy.tolist())
        )
    if show_pink:
        py = -log_f
        all_y.append(py)
        rows.extend(
            {"log_freq": float(xf), "log_power": float(yp), "series": "Pink noise"}
            for xf, yp in zip(log_f.tolist(), py.tolist())
        )
    if show_brown:
        by = -2.0 * log_f
        all_y.append(by)
        rows.extend(
            {"log_freq": float(xf), "log_power": float(yp), "series": "Brown noise"}
            for xf, yp in zip(log_f.tolist(), by.tolist())
        )

    y_concat = np.concatenate(all_y)
    y_lo, y_hi = float(np.min(y_concat)), float(np.max(y_concat))
    y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    x_enc = alt.X("log_freq:Q", title="log(Frequency)", scale=alt.Scale(zero=False))
    y_enc = alt.Y("log_power:Q", title="log(Power)", scale=alt.Scale(domain=[y_lo - y_pad, y_hi + y_pad], zero=False))

    df = pl.DataFrame(rows)
    if not noise_present:
        chart = (
            alt.Chart(df)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                order=alt.Order("log_freq:Q"),
                tooltip=[
                    alt.Tooltip("log_freq:Q", format=".4f", title="log(Frequency)"),
                    alt.Tooltip("log_power:Q", format=".4f", title="log(Power)"),
                ],
            )
            .properties(width=width, height=height)
        )
        return {"chart": chart, "width": width, "height": height}

    domain = ["Spectrum"]
    dash_range: list[list[int]] = [[1, 0]]
    if show_white:
        domain.append("White noise")
        dash_range.append([6, 4])
    if show_pink:
        domain.append("Pink noise")
        dash_range.append([4, 3])
    if show_brown:
        domain.append("Brown noise")
        dash_range.append([2, 2])

    chart = (
        alt.Chart(df)
        .mark_line(strokeWidth=1.8, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            color=alt.Color("series:N", title="Series", scale=alt.Scale(domain=domain), legend=alt.Legend(title="Series")),
            strokeDash=alt.StrokeDash(
                "series:N",
                title="Series",
                scale=alt.Scale(domain=domain, range=dash_range),
                legend=alt.Legend(title="Series"),
            ),
            order=alt.Order("log_freq:Q"),
            tooltip=[
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("log_freq:Q", format=".4f", title="log(Frequency)"),
                alt.Tooltip("log_power:Q", format=".4f", title="log(Power)"),
            ],
        )
        .properties(width=width, height=height)
    )
    return {"chart": chart, "width": width, "height": height}


# ── Main @jasp.analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("SpectralTimeSeries")
def spectral_time_series(data: jasp.Dataset, opts: SpectralTimeSeriesOptions) -> jasp.Report:
    """Spectral Analysis (periodogram, Daniell/Modified Daniell smoothing, log-log PSD)."""
    report = jasp.Report()

    bw_cols = [jasp.TableColumn(key="bandwidth", label="Bandwidth", type="number")]
    if not opts.dependent:
        report.table("spectral_density", "Spectral Density", columns=bw_cols, rows=[])
        return report

    proj_cols = list(dict.fromkeys([c for c in (opts.dependent, opts.time) if c]))
    sub = data.select(proj_cols)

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
        report.callout("spectral_filter_error", prep["error"], level="error", title="Spectral Analysis")
        return report

    if prep.get("empty"):
        report.callout("spectral_empty", "No observations available.", level="warning", title="Spectral Analysis")
        return report

    dims = tuple(max(1, int(item.get("kernelDimension", 1))) for item in opts.kernel_term)
    sp = compute_spectral_step(
        prep["y"],
        opts.na_action,
        opts.kernel,
        opts.kernel_method if opts.kernel else "daniell",
        dims if opts.kernel else (),
        opts.taper,
        opts.demean,
        opts.detrend,
    )

    if sp.get("error"):
        report.callout("spectral_error", sp["error"], level="error", title="Spectral Density")
        return report

    footnotes = [jasp.Footnote(id="fn_na", text=sp["note"])] if sp.get("note") else None
    report.table(
        "spectral_density",
        "Spectral Density",
        columns=bw_cols,
        rows=[{"bandwidth": sp["bandwidth"]}],
        footnotes=footnotes,
    )

    psd = build_psd_plot_step(
        sp["freq"],
        sp["spec"],
        opts.white_noise,
        opts.pink_noise,
        opts.brown_noise,
        560,
        340,
    )
    if "error" in psd:
        report.callout("spectral_plot_err", psd["error"], level="warning", title="Power Spectral Density Plot")
    else:
        report.plot(
            "spectral_psd_plot",
            "Power Spectral Density Plot",
            psd["chart"],
            caption=sp.get("note"),
            width=psd["width"],
            height=psd["height"],
        )
        if sp.get("note"):
            report.callout("spectral_missing_note", sp["note"], level="info", title="Spectral Missing Values")

    return report
