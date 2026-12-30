"""Time Series Descriptives (`DescriptivesTimeSeries`) for `jaspTimeSeriesNeo`."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp

from ._common import (
    _semantic_axis_kwargs,
    _tooltip_format_for_meta,
    build_acf_pacf_step,
    build_ts_plot_step,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    column_meta_to_dict,
    extract_qml_types,
    fit_smoother_1d,
    normalize_ci_level,
    prepare_time_series_step,
    safe_corrcoef_pair,
    safe_mean,
    safe_std,
    safe_var,
    unwrap_jasp_float,
)


class DescriptivesTimeSeriesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    time: str = ""
    time_types: list[str] = Field(default_factory=list, alias="time.types")
    descriptives_table_transposed: bool = Field(default=False, alias="descriptivesTableTransposed")

    # Filtering
    filter: bool = False
    filter_by: Literal["row", "time", "date"] = Field(default="row", alias="filterBy")
    row_start: Any = Field(default=1, alias="rowStart")
    row_end: Any = Field(default=100, alias="rowEnd")
    time_start: Any = Field(default=1.0, alias="timeStart")
    time_end: Any = Field(default=100.0, alias="timeEnd")
    date_start: str = Field(default="", alias="dateStart")
    date_end: str = Field(default="", alias="dateEnd")

    # Time series plot
    time_series_plot: bool = Field(default=True, alias="timeSeriesPlot")
    time_series_plot_type: Literal["points", "line", "both"] = Field(
        default="both", alias="timeSeriesPlotType"
    )
    time_series_plot_distribution: Literal["density", "histogram", "none"] = Field(
        default="none", alias="timeSeriesPlotDistribution"
    )

    # Lag plot
    lag_plot: bool = Field(default=False, alias="lagPlot")
    lag_plot_lag: int = Field(default=1, ge=1, alias="lagPlotLag")
    lag_plot_regression_line: bool = Field(default=True, alias="lagPlotRegressionLine")
    lag_plot_regression_type: Literal["smooth", "linear"] = Field(
        default="smooth", alias="lagPlotRegressionType"
    )
    lag_plot_regression_ci: bool = Field(default=True, alias="lagPlotRegressionCi")
    lag_plot_regression_ci_level: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="lagPlotRegressionCiLevel"
    )

    # ACF
    acf: bool = False
    acf_na_action: Literal["listwise", "longest"] = Field(default="listwise", alias="acfNaAction")
    acf_max_lag: int = Field(default=10, ge=1, alias="acfMaxLag")
    acf_zero_lag: bool = Field(default=False, alias="acfZeroLag")
    acf_ci: bool = Field(default=True, alias="acfCi")
    acf_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="acfCiLevel")
    acf_ci_type: Literal["whiteNoise", "movingAverage"] = Field(
        default="whiteNoise", alias="acfCiType"
    )

    # PACF
    pacf: bool = False
    pacf_na_action: Literal["listwise", "longest"] = Field(default="listwise", alias="pacfNaAction")
    pacf_max_lag: int = Field(default=10, ge=1, alias="pacfMaxLag")
    pacf_ci: bool = Field(default=True, alias="pacfCi")
    pacf_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="pacfCiLevel")

    # Plot sizing
    plot_width: int = Field(default=480, ge=100, le=2400, alias="plotWidth")
    plot_height: int = Field(default=320, ge=100, le=2400, alias="plotHeight")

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

    @field_validator("lag_plot_lag", "acf_max_lag", "pacf_max_lag", "plot_width", "plot_height", mode="before")
    @classmethod
    def _v_int(cls, v: Any) -> int:
        return max(1, coerce_int(v, default=1))

    @field_validator(
        "lag_plot_regression_ci_level",
        "acf_ci_level",
        "pacf_ci_level",
        mode="before",
    )
    @classmethod
    def _v_ci(cls, v: Any) -> float:
        return normalize_ci_level(v, default=0.95)


@jasp.step(cache="auto")
def compute_ts_descriptives_step(y_list: list[float]) -> dict[str, Any]:
    """Compute exact Time Series Descriptive Statistics matching `.tsDescriptivesTable`."""
    arr = np.asarray(y_list, dtype=np.float64)
    n_total = len(arr)
    valid_arr = arr[~np.isnan(arr)]
    n_valid = len(valid_arr)
    n_missing = n_total - n_valid

    if n_valid == 0:
        return {
            "valid": 0,
            "missing": n_missing,
            "mean": math.nan,
            "sd": math.nan,
            "var": math.nan,
            "range": math.nan,
            "min": math.nan,
            "max": math.nan,
            "start": math.nan,
            "end": math.nan,
            "ar": math.nan,
        }

    min_y = float(np.min(valid_arr))
    max_y = float(np.max(valid_arr))
    has_inf = bool(np.any(np.isinf(valid_arr)))
    mean_y = safe_mean(valid_arr) if not has_inf else math.nan
    sd_y = safe_std(valid_arr, ddof=1) if (n_valid >= 2 and not has_inf) else math.nan
    var_y = safe_var(valid_arr, ddof=1) if (n_valid >= 2 and not has_inf) else math.nan
    range_y = float(max_y - min_y) if (math.isfinite(min_y) and math.isfinite(max_y)) else math.nan
    start_y = float(valid_arr[0])
    end_y = float(valid_arr[-1])

    ar1 = math.nan
    if n_total >= 3:
        y_curr = arr[1:]
        y_prev = arr[:-1]
        mask = np.isfinite(y_curr) & np.isfinite(y_prev)
        if int(np.sum(mask)) >= 2:
            yc, yp = y_curr[mask], y_prev[mask]
            if float(np.ptp(yc)) > 0.0 and float(np.ptp(yp)) > 0.0:
                ar1 = safe_corrcoef_pair(yc, yp)

    return {
        "valid": int(n_valid),
        "missing": int(n_missing),
        "mean": mean_y,
        "sd": sd_y,
        "var": var_y,
        "range": range_y,
        "min": min_y,
        "max": max_y,
        "start": start_y,
        "end": end_y,
        "ar": ar1,
    }


@jasp.step(cache="auto")
def build_lag_plot_step(
    y_list: list[float],
    base_rids: list[int],
    y_label: str,
    lag: int,
    add_regression: bool,
    regression_type: Literal["smooth", "linear"],
    add_ci: bool,
    ci_level: float,
    width: int = 440,
    height: int = 380,
    dep_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build theme-free Vega-Lite v6 Lag Plot (`y_t` vs `y_{t - lag}`)."""
    n = len(y_list)
    if lag >= n:
        return {
            "error": (
                f"The specified lag, {lag}, is too large given the {n} observations in the data. "
                "Please choose a smaller lag."
            )
        }
    rows: list[dict[str, Any]] = []
    for i in range(lag, n):
        yt = y_list[i]
        ylag = y_list[i - lag]
        if math.isfinite(yt) and math.isfinite(ylag):
            rows.append({"_row_id": int(base_rids[i]), "x": float(ylag), "y": float(yt)})
    if len(rows) < 2:
        return {"error": f"Fewer than 2 complete lagged pairs available at lag {lag}."}

    df = pl.DataFrame(rows)
    x_arr = df.get_column("x").to_numpy()
    y_arr = df.get_column("y").to_numpy()
    lo = float(min(np.min(x_arr), np.min(y_arr)))
    hi = float(max(np.max(x_arr), np.max(y_arr)))
    pad = 0.05 * (hi - lo) if hi > lo else 1.0
    dom = [lo - pad, hi + pad]

    ax_kw, base_y_title = _semantic_axis_kwargs(dep_meta, y_label)
    tt_fmt = _tooltip_format_for_meta(dep_meta)
    x_title = f"{base_y_title} (t - {lag})"
    y_title = f"{base_y_title} (t)"
    x_scale = alt.Scale(domain=dom, zero=False)
    y_scale = alt.Scale(domain=dom, zero=False)
    x_enc = (
        alt.X("x:Q", title=x_title, scale=x_scale, axis=alt.Axis(**ax_kw))
        if ax_kw
        else alt.X("x:Q", title=x_title, scale=x_scale)
    )
    y_enc = (
        alt.Y("y:Q", title=y_title, scale=y_scale, axis=alt.Axis(**ax_kw))
        if ax_kw
        else alt.Y("y:Q", title=y_title, scale=y_scale)
    )

    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    pts = (
        alt.Chart(df)
        .mark_circle(size=48, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            opacity=alt.when(sel).then(alt.value(0.85)).otherwise(alt.value(0.25)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("x:Q", format=tt_fmt, title=x_title),
                alt.Tooltip("y:Q", format=tt_fmt, title=y_title),
            ],
        )
        .add_params(sel)
    )

    layers: list[alt.Chart] = [pts]
    if add_regression:
        fit = fit_smoother_1d(
            x_arr,
            y_arr,
            method="lm" if regression_type == "linear" else "loess",
            ci_level=ci_level,
        )
        if fit is not None:
            xg, yh, clo, chi = fit
            fit_df = pl.DataFrame({"x": xg.tolist(), "y": yh.tolist(), "lo": clo.tolist(), "hi": chi.tolist()})
            if add_ci:
                y_lo_enc = (
                    alt.Y("lo:Q", title=y_title, scale=y_scale, axis=alt.Axis(**ax_kw))
                    if ax_kw
                    else alt.Y("lo:Q", title=y_title, scale=y_scale)
                )
                ribbon = (
                    alt.Chart(fit_df)
                    .mark_area(opacity=0.2, clip=True)
                    .encode(x=x_enc, y=y_lo_enc, y2="hi:Q")
                )
                layers.insert(0, ribbon)
            line = (
                alt.Chart(fit_df)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(x=x_enc, y=y_enc)
            )
            layers.append(line)

    chart = alt.layer(*layers).properties(width=width, height=height)
    return {"chart": chart, "width": width, "height": height}


_TS_STAT_DEFS: list[tuple[str, str, Literal["int", "number"]]] = [
    ("valid", "Valid", "int"),
    ("missing", "Missing", "int"),
    ("mean", "Mean", "number"),
    ("sd", "Std. Deviation", "number"),
    ("var", "Variance", "number"),
    ("range", "Range", "number"),
    ("min", "Minimum", "number"),
    ("max", "Maximum", "number"),
    ("start", "Start", "number"),
    ("end", "End", "number"),
    ("ar", "Lag 1 Autocorrelation", "number"),
]


@jasp.analysis("DescriptivesTimeSeries")
def descriptives_time_series(data: jasp.Dataset, opts: DescriptivesTimeSeriesOptions) -> jasp.Report:
    """Time Series Descriptives analysis."""
    report = jasp.Report()

    if not opts.dependent:
        if not opts.descriptives_table_transposed:
            report.table(
                "ts_descriptives",
                "Descriptive Statistics",
                columns=[jasp.TableColumn(key="stat", label="", type="string")],
                rows=[{"stat": lbl} for _, lbl, _ in _TS_STAT_DEFS],
            )
        else:
            cols = [jasp.TableColumn(key="variable", label="", type="string")] + [
                jasp.TableColumn(key=k, label=lbl, type=t) for k, lbl, t in _TS_STAT_DEFS
            ]
            report.table("ts_descriptives", "Descriptive Statistics", columns=cols, rows=[])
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
    dep_fmt_spec = (
        jasp.ColumnFormatSpec.from_column_meta(dep_meta_obj)
        if (
            dep_meta_obj.semantic in ("currency", "percent", "unit")
            or dep_meta_obj.data_type == "duration"
        )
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
        report.callout("ts_filter_error", prep["error"], level="error", title="Time Series Descriptives")
        return report

    if prep.get("empty"):
        report.callout(
            "ts_empty",
            "No observations available for Time Series Descriptives.",
            level="warning",
            title="Time Series Descriptives",
        )
        return report

    y_list: list[float] = prep["y"]
    t_list: list[float] = prep["t"]
    is_date: bool = prep["is_date"]
    base_rids: list[int] = prep["base_rids"]

    stats_out = compute_ts_descriptives_step(y_list)
    _VALUE_SCALE_KEYS = frozenset({"mean", "sd", "range", "min", "max", "start", "end"})
    _, dep_col_header = _semantic_axis_kwargs(dep_meta_dict, dep_disp)
    if not opts.descriptives_table_transposed:
        report.table(
            "ts_descriptives",
            "Descriptive Statistics",
            columns=[
                jasp.TableColumn(key="stat", label="", type="string"),
                jasp.TableColumn(key="val", label=dep_col_header, type="number"),
            ],
            rows=[{"stat": lbl, "val": stats_out[k]} for k, lbl, _ in _TS_STAT_DEFS],
        )
    else:
        cols_nt = [jasp.TableColumn(key="variable", label="", type="string")] + [
            jasp.TableColumn(
                key=k,
                label=lbl,
                type=t,
                format_spec=(dep_fmt_spec if (dep_fmt_spec is not None and k in _VALUE_SCALE_KEYS) else None),
            )
            for k, lbl, t in _TS_STAT_DEFS
        ]
        row_nt: dict[str, Any] = {"variable": dep_disp}
        for k, _, _ in _TS_STAT_DEFS:
            row_nt[k] = stats_out[k]
        report.table("ts_descriptives", "Descriptive Statistics", columns=cols_nt, rows=[row_nt])

    if opts.time_series_plot:
        ts_out = build_ts_plot_step(
            y_list,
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
            dep_meta_dict,
        )
        if "error" in ts_out:
            report.callout("ts_plot_err", ts_out["error"], level="warning", title="Time Series Plot")
        else:
            report.plot("ts_plot", "Time Series Plot", ts_out["chart"], width=ts_out["width"], height=ts_out["height"])

    if opts.lag_plot:
        lag_out = build_lag_plot_step(
            y_list,
            base_rids,
            dep_disp,
            opts.lag_plot_lag,
            opts.lag_plot_regression_line,
            opts.lag_plot_regression_type if opts.lag_plot_regression_line else "smooth",
            opts.lag_plot_regression_ci if opts.lag_plot_regression_line else False,
            opts.lag_plot_regression_ci_level
            if (opts.lag_plot_regression_line and opts.lag_plot_regression_ci)
            else 0.95,
            440,
            380,
            dep_meta_dict,
        )
        if "error" in lag_out:
            report.callout("ts_lag_err", lag_out["error"], level="warning", title="Lag Plot")
        else:
            report.plot("ts_lag_plot", "Lag Plot", lag_out["chart"], width=lag_out["width"], height=lag_out["height"])

    if opts.acf:
        acf_out = build_acf_pacf_step(
            y_list,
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
            report.callout("ts_acf_err", acf_out["error"], level="warning", title="Autocorrelation Function")
        else:
            report.plot(
                "ts_acf_plot",
                "Autocorrelation Function",
                acf_out["chart"],
                caption=acf_out.get("note"),
                width=acf_out["width"],
                height=acf_out["height"],
            )
            if acf_out.get("note"):
                report.callout("ts_acf_note", acf_out["note"], level="info", title="ACF Missing Values")

    if opts.pacf:
        pacf_out = build_acf_pacf_step(
            y_list,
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
            report.callout("ts_pacf_err", pacf_out["error"], level="warning", title="Partial Autocorrelation Function")
        else:
            report.plot(
                "ts_pacf_plot",
                "Partial Autocorrelation Function",
                pacf_out["chart"],
                caption=pacf_out.get("note"),
                width=pacf_out["width"],
                height=pacf_out["height"],
            )
            if pacf_out.get("note"):
                report.callout("ts_pacf_note", pacf_out["note"], level="info", title="PACF Missing Values")

    return report
