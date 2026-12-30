"""Shared strict Time/Date preparation and CAS-cached Vega-Lite v6 step helpers for `jaspTimeSeriesNeo`.

Delegates numerical primitives (`safe_mean`, `safe_std`, `safe_var`, `safe_corrcoef_pair`,
`fit_smoother_1d`, `complete_series`, `compute_sample_acf`, `compute_sample_pacf`,
`compute_acf_bartlett_bounds`) to `jasp_stats` and chart/KDE builders (`fft_gaussian_kde`,
`time_axis_encoding`, `time_series_chart`, `acf_pacf_chart`) to `jasp_graphs`.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import numpy as np
from scipy import stats as sp_stats

import jasp
import jasp_graphs as jg
from jasp_graphs import bw_nrd0 as safe_bw_nrd0, fft_gaussian_kde
from jasp_graphs.timeseries import acf_pacf_chart, time_axis_encoding, time_series_chart
from jasp_stats.correlations import safe_corrcoef_pair
from jasp_stats.moments import safe_mean, safe_std, safe_var
from jasp_stats.timeseries import (
    complete_series,
    compute_acf_bartlett_bounds,
    compute_sample_acf,
    compute_sample_pacf,
    fit_smoother_1d,
    loess_1d as _loess_1d,
    loess_eval_weights as _loess_eval_weights,
)


# ── Strict Time / Date Preparation (exact port of .tsPrepareData) ────────────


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
    y_series = jasp.series_to_numeric_float(df.get_column(dependent), dep_meta)
    y_list = [math.nan if v is None else float(v) for v in y_series.to_list()]
    row_nums = [int(r) + 1 for r in df.get_column("__row_id").to_list()]
    base_rids = [int(r) for r in df.get_column("__row_id").to_list()]
    orig_positions = list(range(n))

    cov_cols_raw: list[list[float]] = []
    for c in covariates:
        c_meta = sub.column_meta(c)
        cs = jasp.series_to_numeric_float(df.get_column(c), c_meta)
        cov_cols_raw.append([math.nan if v is None else float(v) for v in cs.to_list()])

    notes: list[dict[str, str]] = []
    time_fallback = False
    is_date = False

    if time_col:
        t_series = df.get_column(time_col)
        interp = jasp.interpret_time_values(t_series.to_list(), dtype=t_series.dtype)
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
            r_start_u = jasp.qml.unwrap_component_scalar(row_start_raw)
            r_end_u = jasp.qml.unwrap_component_scalar(row_end_raw)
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
                ts_u = jasp.qml.unwrap_component_scalar(time_start_raw)
                te_u = jasp.qml.unwrap_component_scalar(time_end_raw)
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
                    p_s = jasp.interpret_time_values([ds])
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
                    p_e = jasp.interpret_time_values([de])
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
                    f"The selected Time variable ranges from {jasp.epoch_to_display_utc(min(f_vals))} to "
                    f"{jasp.epoch_to_display_utc(max(f_vals))} (UTC). "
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


# ── Shared Theme-Free Vega-Lite v6 Plot Step Wrappers ────────────────────────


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
    if int(np.sum(np.isfinite(y_arr))) < 1:
        return {"error": f"No finite observations to plot for '{y_label}'."}

    chart = time_series_chart(
        t_list,
        y_list,
        row_ids=base_rids,
        is_date=is_date,
        time_meta=time_meta,
        y_meta=dep_meta,
        x_label=x_label,
        y_label=y_label,
        plot_type=plot_type,
        distribution=distribution,
        selectable=True,
        width=width,
        height=height,
    )
    return {"chart": chart, "width": width, "height": height}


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

    chart = acf_pacf_chart(
        lags,
        vals,
        ci_upper=band_upper if (show_ci and band_lags) else None,
        ci_lower=band_lower if (show_ci and band_lags) else None,
        ci_lags=band_lags if (show_ci and band_lags) else None,
        y_title=kind,
        show_ci=bool(show_ci and band_lags),
        style="stem",
        width=width,
        height=height,
    )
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


__all__ = [
    "_loess_1d",
    "_loess_eval_weights",
    "_semantic_axis_kwargs",
    "_tooltip_format_for_meta",
    "build_acf_pacf_step",
    "build_ts_plot_step",
    "complete_series",
    "compute_acf_bartlett_bounds",
    "compute_sample_acf",
    "compute_sample_pacf",
    "fft_gaussian_kde",
    "fit_smoother_1d",
    "prepare_time_series_step",
    "safe_bw_nrd0",
    "safe_corrcoef_pair",
    "safe_mean",
    "safe_std",
    "safe_var",
    "time_axis_encoding",
]
