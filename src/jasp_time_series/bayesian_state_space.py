"""Bayesian Gaussian State Space Models (`bayesianStateSpace`) for `jaspTimeSeriesNeo`.

Reuses the shared CAS-cached `@jasp.step` workers, D11 `_end` column token hygiene, and
option schemas from `jasp_bayes.bsts` (powered by pure-Rust `jaspbayes_rs`), while
providing theme-free Vega-Lite v6 ribbon/component charts without `order` on `mark_area`
(ensuring visible CI ribbons), exact CRAN `bsts::residuals.bsts` residual sign (`state - y`),
and Boom-matching diffuse MCMC initialization for dynamic regression + trend components.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp
import jasp_graphs as jg
from jasp_bayes.bsts import (
    BstsBaseOptions,
    SeasonalitySpec,
    build_bsts_design_matrix,
    build_bsts_prediction_chart,
    build_probability_control_chart,
    extract_state_arrays,
    fit_bsts_step,
    inclusion_bf_and_note,
    predict_bsts_step,
    prepare_bsts_series_step,
    resolve_burn,
    time_axis_encoding,
)
from jasp_bayes.core import import_jaspbayes
from jasp_stats import r_quantile

BayesianStateSpaceOptions = BstsBaseOptions


def _col_quantiles(mat: np.ndarray, probs: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Compute column-wise R Type-7 quantiles across MCMC draws `(M_ret, T)`."""
    n_time = mat.shape[1]
    if mat.shape[0] == 0:
        return (
            np.full(n_time, np.nan, dtype=np.float64),
            np.full(n_time, np.nan, dtype=np.float64),
        )
    if bool(np.all(np.isfinite(mat))):
        qs = np.quantile(mat, [probs[0], probs[1]], axis=0, method="linear")
        return np.asarray(qs[0], dtype=np.float64), np.asarray(qs[1], dtype=np.float64)

    lo = np.full(n_time, np.nan, dtype=np.float64)
    hi = np.full(n_time, np.nan, dtype=np.float64)
    p_arr = [probs[0], probs[1]]
    for t in range(n_time):
        col = mat[:, t]
        fin = col[np.isfinite(col)]
        if len(fin) == 0:
            continue
        q = r_quantile(fin, p_arr, qtype=7)
        lo[t] = float(q[0])
        hi[t] = float(q[1])
    return lo, hi


def build_ribbon_line_chart(
    t_list: list[float],
    mean_arr: np.ndarray,
    lo_arr: np.ndarray,
    hi_arr: np.ndarray,
    is_date: bool,
    time_meta: dict[str, Any] | None,
    x_label: str,
    y_label: str,
    *,
    obs_y: list[float] | None = None,
    base_rids: list[int] | None = None,
    hlines: Sequence[float] = (),
    width: int = 560,
    height: int = 320,
) -> alt.LayerChart:
    """Theme-free Vega-Lite v6 credible-interval ribbon + mean line (+ optional observations/hlines).

    Omits `order` on `mark_area` (Vega-Lite compiles `order` on `area` into per-step facet groups,
    rendering zero-width invisible ribbons) while retaining `order=step` on `mark_line`.
    """
    rows: list[dict[str, Any]] = []
    for idx, (tv, mv, lv, hv) in enumerate(
        zip(t_list, mean_arr.tolist(), lo_arr.tolist(), hi_arr.tolist())
    ):
        t_val: Any = jasp.epoch_to_iso_utc(tv) if is_date else float(tv)
        rows.append(
            {
                "step": idx,
                "t": t_val,
                "mean": float(mv) if math.isfinite(mv) else None,
                "lo": float(lv) if math.isfinite(lv) else None,
                "hi": float(hv) if math.isfinite(hv) else None,
            }
        )
    df = pl.DataFrame(
        rows,
        schema={
            "step": pl.Int64,
            "t": pl.String if is_date else pl.Float64,
            "mean": pl.Float64,
            "lo": pl.Float64,
            "hi": pl.Float64,
        },
    )

    all_y = [
        v for v in mean_arr.tolist() + lo_arr.tolist() + hi_arr.tolist() if math.isfinite(v)
    ]
    if obs_y is not None:
        all_y.extend([v for v in obs_y if math.isfinite(v)])
    all_y.extend([float(v) for v in hlines if math.isfinite(v)])
    if not all_y:
        all_y = [0.0, 1.0]
    y_lo, y_hi = float(min(all_y)), float(max(all_y))
    y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    y_scale = alt.Scale(domain=[y_lo - y_pad, y_hi + y_pad], zero=False)
    x_enc, x_tt = time_axis_encoding("t", x_label, is_date, time_meta)

    layers: list[alt.Chart] = [
        alt.Chart(df)
        .mark_area(opacity=0.28, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("lo:Q", title=y_label, scale=y_scale),
            y2="hi:Q",
        ),
    ]

    if hlines:
        hl_vals = [float(v) for v in hlines if math.isfinite(v)]
        if hl_vals:
            hl_df = pl.DataFrame({"y_hl": hl_vals})
            layers.append(
                alt.Chart(hl_df)
                .mark_rule(strokeDash=[5, 4], strokeWidth=1.2, opacity=0.75, clip=True)
                .encode(y=alt.Y("y_hl:Q", title=y_label, scale=y_scale))
            )

    layers.append(
        alt.Chart(df)
        .mark_line(strokeWidth=1.8, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("mean:Q", title=y_label, scale=y_scale),
            order=alt.Order("step:Q"),
            tooltip=[
                x_tt,
                alt.Tooltip("mean:Q", format=".4f", title="Mean"),
                alt.Tooltip("lo:Q", format=".4f", title="Lower"),
                alt.Tooltip("hi:Q", format=".4f", title="Upper"),
            ],
        )
    )

    if obs_y is not None and base_rids is not None:
        pt_rows = [
            {
                "_row_id": int(rid),
                "t": jasp.epoch_to_iso_utc(tv) if is_date else float(tv),
                "y": float(yv),
            }
            for tv, yv, rid in zip(t_list, obs_y, base_rids)
            if math.isfinite(yv)
        ]
        if pt_rows:
            pt_df = pl.DataFrame(pt_rows)
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            layers.append(
                alt.Chart(pt_df)
                .mark_circle(size=36, clip=True)
                .encode(
                    x=x_enc,
                    y=alt.Y("y:Q", title=y_label, scale=y_scale),
                    opacity=alt.when(sel).then(alt.value(0.85)).otherwise(alt.value(0.25)),
                    tooltip=[
                        alt.Tooltip("_row_id:Q", title="Row"),
                        x_tt,
                        alt.Tooltip("y:Q", format=".4f", title="Observed"),
                    ],
                )
                .add_params(sel)
            )

    return alt.layer(*layers).properties(width=width, height=height)


def build_component_states_chart(
    comp_names: list[str],
    comp_mats: list[np.ndarray],
    t_list: list[float],
    is_date: bool,
    time_meta: dict[str, Any] | None,
    width: int = 560,
    panel_height: int = 190,
) -> tuple[alt.LayerChart | alt.VConcatChart, int]:
    """Build vertically concatenated component state plots with independent y-scales."""
    panels: list[alt.LayerChart] = []
    for nm, mat in zip(comp_names, comp_mats):
        mean_v = np.mean(mat, axis=0)
        lo_v, hi_v = _col_quantiles(mat, (0.025, 0.975))
        ch = build_ribbon_line_chart(
            t_list,
            mean_v,
            lo_v,
            hi_v,
            is_date,
            time_meta,
            "Time",
            "State contribution",
            width=width,
            height=panel_height,
        ).properties(title=jg.decode_label(nm))
        panels.append(ch)
    if len(panels) == 1:
        return panels[0], panel_height + 40
    combined = alt.vconcat(*panels, spacing=14).resolve_scale(y="independent")
    return combined, len(panels) * (panel_height + 40)


def _attach_dynamic_regression_with_diffuse_inits(
    component_specs: list[dict[str, Any]],
    y_list: list[float],
    X_dyn: np.ndarray,
) -> None:
    """Attach `dynamic_regression` with Boom-matching diffuse MCMC initial values."""
    y_fin = np.asarray([v for v in y_list if math.isfinite(v)], dtype=np.float64)
    sdy = float(np.std(y_fin, ddof=1)) if len(y_fin) >= 2 else 1.0
    if not math.isfinite(sdy) or sdy <= 0.0:
        sdy = 1.0

    k_dyn = int(X_dyn.shape[1])
    sigma_priors: list[dict[str, Any]] = []
    for j in range(k_dyn):
        col_j = X_dyn[:, j]
        sdx = float(np.std(col_j, ddof=1)) if len(col_j) >= 2 else 1.0
        if not math.isfinite(sdx) or sdx <= 0.0:
            sdx = 1.0
        sigma_priors.append(
            {
                "sigma_guess": 0.01 * sdy / sdx,
                "sample_size": 1.0,
                "initial_value": 1.0,
            }
        )

    diffuse_sd = min(sdy, max(0.2 * sdy, 0.01 * sdy))
    for spec in component_specs:
        ctype = spec.get("type")
        if ctype == "local_level" and "sigma_prior" not in spec:
            spec["sigma_prior"] = {
                "sigma_guess": 0.01 * sdy,
                "sample_size": 0.01,
                "upper_limit": sdy,
                "initial_value": diffuse_sd,
            }
        elif ctype == "local_linear_trend":
            if "level_sigma_prior" not in spec:
                spec["level_sigma_prior"] = {
                    "sigma_guess": 0.01 * sdy,
                    "sample_size": 0.01,
                    "upper_limit": sdy,
                    "initial_value": diffuse_sd,
                }
            if "slope_sigma_prior" not in spec:
                spec["slope_sigma_prior"] = {
                    "sigma_guess": 0.01 * sdy,
                    "sample_size": 0.01,
                    "upper_limit": sdy,
                    "initial_value": diffuse_sd,
                }

    dyn_spec: dict[str, Any] = {
        "type": "dynamic_regression",
        "name": "dynamic",
        "x_dynamic": X_dyn.ravel(order="C").tolist(),
        "k_dyn": k_dyn,
        "sigma_priors": sigma_priors,
    }
    insert_idx = next(
        (i for i, c in enumerate(component_specs) if c.get("type") == "seasonal"),
        len(component_specs),
    )
    component_specs.insert(insert_idx, dyn_spec)


def run_bayesian_state_space(
    data: jasp.Dataset,
    opts: BstsBaseOptions,
    *,
    node_prefix: str = "bsts",
    coef_table_style: Literal["time_series", "bsts"] = "time_series",
) -> jasp.Report:
    """Execute Bayesian Gaussian State Space Models for `jaspTimeSeriesNeo`."""
    p = jasp.slug_node_id(node_prefix) or "bsts"
    report = jasp.Report()

    summary_cols = [
        jasp.TableColumn(key="resSd", label="Residual SD", type="number"),
        jasp.TableColumn(key="predSd", label="Prediction SD", type="number"),
        jasp.TableColumn(key="R2", label="R\u00b2", type="number"),
        jasp.TableColumn(key="relGof", label="Harvey's goodness of fit", type="number"),
    ]

    has_any_state_component = bool(
        opts.autoregressive_component
        or opts.local_level_component
        or opts.local_linear_trend_component
        or opts.semi_local_linear_trend_component
        or len(opts.seasonalities) > 0
    )

    if not opts.dependent or not has_any_state_component:
        report.table(f"{p}_model_summary", "Model Summary", columns=summary_cols, rows=[])
        return report

    raw_draws = jasp.qml.unwrap_component_scalar(opts.mcmc_draws)
    try:
        draws_f = float(raw_draws)
    except (TypeError, ValueError):
        draws_f = math.nan
    if not math.isfinite(draws_f) or draws_f < 1.0 or draws_f != math.floor(draws_f):
        report.callout(
            f"{p}_draws_err",
            "Desired MCMC draws must be a positive whole number.",
            level="error",
            title="Bayesian State Space",
        )
        return report
    mcmc_draws = int(draws_f)

    proj_cols = list(
        dict.fromkeys(
            [c for c in [opts.dependent, opts.time, *opts.covariates, *opts.fixed_factors] if c]
        )
    )
    sub = data.select(proj_cols)
    disp_map = {c: data.display_name(c) for c in proj_cols}
    metas = {c: data.column_meta(c) for c in proj_cols}
    time_meta_obj = metas.get(opts.time) if opts.time else None
    time_meta_dict = (
        jasp.column_meta_to_dict(time_meta_obj)
        if (time_meta_obj is not None and time_meta_obj.data_type in ("date", "datetime"))
        else None
    )

    prep = prepare_bsts_series_step(sub, opts.dependent, opts.time)
    for note in prep.get("notes") or []:
        report.callout(
            note["id"],
            note["text"],
            level=note.get("level", "info"),  # type: ignore[arg-type]
            title=note.get("title"),
        )

    if prep.get("error"):
        report.callout(f"{p}_prep_err", prep["error"], level="error", title="Bayesian State Space")
        return report
    if prep.get("empty"):
        report.callout(
            f"{p}_empty", "No observations available.", level="warning", title="Bayesian State Space"
        )
        return report

    y_list: list[float] = prep["y"]
    t_list: list[float] = prep["t"]
    is_date: bool = prep["is_date"]
    base_rids: list[int] = prep["base_rids"]
    orig_positions: list[int] = prep["orig_positions"]

    n_obs_y = sum(1 for v in y_list if math.isfinite(v))
    if (opts.local_level_component or opts.semi_local_linear_trend_component) and n_obs_y < 2:
        report.callout(
            f"{p}_obs_err",
            "At least two observed values of the dependent variable are required to initialize a local level or semilocal trend component.",
            level="error",
            title="Bayesian State Space",
        )
        return report
    if n_obs_y < 2:
        report.callout(
            f"{p}_obs_err",
            "At least two observed values of the dependent variable are required.",
            level="error",
            title="Bayesian State Space",
        )
        return report

    component_specs: list[dict[str, Any]] = []
    if opts.autoregressive_component:
        if opts.autoregressive_lag_selection_method == "manual":
            component_specs.append({"type": "ar", "lags": int(opts.autoregressive_lags)})
        else:
            component_specs.append({"type": "auto_ar", "lags": int(opts.autoregressive_max_lags)})
    if opts.local_level_component:
        component_specs.append({"type": "local_level"})
    if opts.local_linear_trend_component:
        component_specs.append({"type": "local_linear_trend"})
    if opts.semi_local_linear_trend_component:
        component_specs.append({"type": "semilocal_linear_trend"})

    for seas in opts.seasonalities:
        sc: dict[str, Any] = {
            "type": "seasonal",
            "nseasons": int(seas.number),
            "season_duration": int(seas.duration),
        }
        seas_nm = jg.decode_label(seas.name.strip())
        if seas_nm:
            sc["name"] = seas_nm
        if seas.inverse_gamma_prior_sd is not None:
            sc["sigma_prior"] = {
                "sigma_guess": float(seas.inverse_gamma_prior_sd),
                "sample_size": float(seas.inverse_gamma_prior_n),
            }
        if seas.normal_prior_sd is not None:
            sc["initial_state_prior"] = {
                "mu": float(seas.normal_prior_mean),
                "sigma": float(seas.normal_prior_sd),
            }
        component_specs.append(sc)

    has_level = bool(
        opts.local_level_component
        or opts.local_linear_trend_component
        or opts.semi_local_linear_trend_component
    )

    has_predictors_assigned = bool(opts.covariates or opts.fixed_factors)
    effective_horizon = 0 if has_predictors_assigned else int(opts.prediction_horizon)

    x_static_flat: list[float] | None = None
    k_static = 0
    static_col_names: list[str] | None = None
    x_dyn_flat: list[float] | None = None
    k_dyn = 0
    prior_inc_probs: list[float] | None = None
    null_model_cols: list[bool] = []
    null_model_intercept_cols: list[bool] = []

    if has_predictors_assigned:
        terms = opts.model_terms or [
            {"components": [v], "isNuisance": False} for v in [*opts.covariates, *opts.fixed_factors]
        ]
        df_full = sub.to_polars()
        df_ordered = df_full[orig_positions]
        dm = build_bsts_design_matrix(
            df_ordered, terms, opts.covariates, opts.fixed_factors, disp_map, metas
        )
        if dm.get("error"):
            report.callout(f"{p}_cov_err", dm["error"], level="error", title="Bayesian State Space")
            return report

        if not math.isfinite(opts.expected_predictors) or opts.expected_predictors <= 0.0:
            report.callout(
                f"{p}_exp_err",
                "The expected number of predictors must be larger than 0.",
                level="error",
                title="Bayesian State Space",
            )
            return report

        X: np.ndarray = dm["X"]
        static_col_names = dm["col_names"]
        k_static = int(X.shape[1])
        x_static_flat = X.ravel(order="C").tolist()
        null_model_cols = list(dm["null_flags"])
        force_intercept = not has_level
        null_model_intercept_cols = [bool(force_intercept and f) for f in dm["is_intercept_col"]]

        if any(null_model_cols) or force_intercept:
            base_p = min(1.0, float(opts.expected_predictors) / float(k_static))
            probs = [base_p] * k_static
            for j in range(k_static):
                if null_model_cols[j] or null_model_intercept_cols[j]:
                    probs[j] = 1.0
                if bool(np.all(X[:, j] == 0.0)):
                    probs[j] = 0.0
            prior_inc_probs = probs

        if opts.dynamic_regression_component and k_static > 1:
            X_dyn = X[:, 1:]
            _attach_dynamic_regression_with_diffuse_inits(component_specs, y_list, X_dyn)

    fit_out = fit_bsts_step(
        y_list,
        x_static_flat,
        k_static,
        static_col_names,
        x_dyn_flat,
        k_dyn,
        component_specs,
        prior_inc_probs,
        float(opts.expected_predictors),
        mcmc_draws,
        float(opts.mcmc_timeout_seconds),
        int(opts.seed),
    )
    if fit_out.get("error"):
        report.callout(f"{p}_fit_err", fit_out["error"], level="error", title="Bayesian State Space")
        return report

    fit: dict[str, Any] = fit_out["fit"]

    burn, burn_err = resolve_burn(fit, opts)
    if burn_err is not None or burn is None:
        report.callout(f"{p}_burn_err", burn_err or "Invalid burn-in.", level="error", title="Burn-in")
        return report

    niter = int(fit["niter"])
    n_time = int(fit["n_time"])

    # Table 1: Model Summary
    jb = import_jaspbayes("Bayesian State Space Models")
    summ = jb.summarize_bsts(fit, burn=burn)
    summary_notes: list[jasp.Footnote] = []
    if niter < mcmc_draws:
        burn_msg = (
            f"Only {niter} draws were sampled out of the desired {mcmc_draws}. "
            f"Additionally, {burn} MCMC draws out of {niter} are discarded as burn in."
        )
    else:
        burn_msg = f"{burn} MCMC draws out of {niter} are discarded as burn in."
    if opts.local_level_component:
        burn_msg = (
            f"{burn_msg}\nThe local level component has been selected (by default). "
            "If you wish to adjust the model, you can do so under 'Model Components'."
        )
    summary_notes.append(jasp.Footnote(id="fn_burn", text=burn_msg))

    rel_gof: float | None = float(summ["relative_gof"])
    if not math.isfinite(rel_gof):
        rel_gof = None
        gof_msg = (
            "Harvey's goodness of fit is unavailable when the dependent variable contains missing observations."
            if any(not math.isfinite(v) for v in y_list)
            else "Harvey's goodness of fit could not be computed."
        )
        summary_notes.append(
            jasp.Footnote(id="fn_gof", text=gof_msg, targets=[jasp.FootnoteTarget(row=0, col="relGof")])
        )

    report.table(
        f"{p}_model_summary",
        "Model Summary",
        columns=summary_cols,
        rows=[
            {
                "resSd": float(summ["residual_sd"]),
                "predSd": float(summ["prediction_sd"]),
                "R2": float(summ["rsquare"]),
                "relGof": rel_gof,
            }
        ],
        footnotes=summary_notes,
    )

    # Tables 2 & 3: Posterior Summary of Static Regression Coefficients
    if opts.posterior_summary_table and k_static > 0 and static_col_names:
        beta_all = np.asarray(fit["beta"], dtype=np.float64).reshape(niter, k_static)
        beta_ret = beta_all[burn:, :]
        n_ret = int(beta_ret.shape[0])
        prior_inc_vec = list(fit["prior_inclusion_probabilities"])
        absorbed_idx = fit.get("absorbed_intercept_column")

        ci_lvl = float(opts.posterior_summary_ci_level)
        ci_pct_str = f"{100.0 * ci_lvl:g}% Credible Interval"
        p_lo, p_hi = (1.0 - ci_lvl) / 2.0, 1.0 - (1.0 - ci_lvl) / 2.0

        post_inc_all = np.mean(beta_ret != 0.0, axis=0)
        order_j = sorted(range(k_static), key=lambda j: (-float(post_inc_all[j]), j))

        include_inline_cond = bool(opts.show_coef_mean_inc)
        is_bsts_style = coef_table_style == "bsts"

        coef_cols = [
            jasp.TableColumn(key="coef", label="Coefficients", type="string"),
            jasp.TableColumn(key="priorIncP", label="P(incl)", type="number"),
            jasp.TableColumn(key="postIncP", label="P(incl|data)", type="number"),
            jasp.TableColumn(key="BFinc", label="BF\u1d62\u2099\u1d9c\u2097", type="number"),
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
        ]
        if include_inline_cond:
            coef_cols.extend(
                [
                    jasp.TableColumn(key="meanInc", label="Mean\u1d62\u2099\u1d9c\u2097", type="number"),
                    jasp.TableColumn(key="sdInc", label="SD\u1d62\u2099\u1d9c\u2097", type="number"),
                ]
            )
        coef_cols.extend(
            [
                jasp.TableColumn(key="lowerCri", label="Lower", type="number", overtitle=ci_pct_str),
                jasp.TableColumn(key="upperCri", label="Upper", type="number", overtitle=ci_pct_str),
            ]
        )

        coef_rows: list[dict[str, Any]] = []
        coef_fns: list[jasp.Footnote] = [
            jasp.Footnote(
                id="fn_avg",
                text=(
                    "Mean, SD, and Credible Interval include all retained draws, including zeros when a predictor was excluded."
                    if is_bsts_style
                    else "Estimates include all retained draws, including zeros when a predictor was excluded."
                ),
            )
        ]
        if include_inline_cond:
            coef_fns.append(
                jasp.Footnote(
                    id="fn_inc",
                    text=(
                        "Mean\u1d62\u2099\u1d9c\u2097 and SD\u1d62\u2099\u1d9c\u2097 summarize only retained draws in which "
                        "the predictor was included (its coefficient was nonzero)."
                    ),
                )
            )
        if opts.dynamic_regression_component:
            coef_fns.append(
                jasp.Footnote(
                    id="fn_dyn",
                    text=(
                        "With dynamic regression, every predictor also has a time-varying effect. "
                        "Inclusion probabilities and Bayes factors concern only the constant (static) "
                        "coefficient: whether a predictor has a constant effect in addition to its "
                        "time-varying effect."
                    ),
                )
            )

        for row_idx, j in enumerate(order_j):
            col_draws = beta_ret[:, j]
            absorbed = absorbed_idx is not None and int(absorbed_idx) == j
            p_inc = float(prior_inc_vec[j]) if j < len(prior_inc_vec) else math.nan
            q_inc = float(post_inc_all[j])
            in_null = bool(null_model_cols[j]) if j < len(null_model_cols) else False
            null_int = (
                bool(null_model_intercept_cols[j]) if j < len(null_model_intercept_cols) else False
            )

            bf_val, bf_note = inclusion_bf_and_note(
                absorbed=absorbed,
                prior_inc=p_inc,
                post_inc=q_inc,
                n_retained=n_ret,
                in_null_model=in_null,
                null_model_intercept=null_int,
                include_cond_cols=include_inline_cond,
            )
            if absorbed:
                row_d: dict[str, Any] = {
                    "coef": static_col_names[j],
                    "priorIncP": None,
                    "postIncP": None,
                    "BFinc": None,
                    "mean": None,
                    "sd": None,
                    "lowerCri": None,
                    "upperCri": None,
                }
                if include_inline_cond:
                    row_d["meanInc"] = None
                    row_d["sdInc"] = None
                coef_rows.append(row_d)
            else:
                q_vals = r_quantile(col_draws, [p_lo, p_hi], qtype=7)
                sd_v = float(np.std(col_draws, ddof=1)) if n_ret > 1 else math.nan
                row_d = {
                    "coef": static_col_names[j],
                    "priorIncP": p_inc,
                    "postIncP": q_inc,
                    "BFinc": bf_val,
                    "mean": float(np.mean(col_draws)),
                    "sd": sd_v,
                    "lowerCri": float(q_vals[0]),
                    "upperCri": float(q_vals[1]),
                }
                if include_inline_cond:
                    inc_draws = col_draws[col_draws != 0.0]
                    n_inc = int(len(inc_draws))
                    if n_inc == 0:
                        row_d["meanInc"] = None
                        row_d["sdInc"] = None
                        coef_fns.append(
                            jasp.Footnote(
                                id=f"fn_inc_zero_{row_idx}",
                                text="No retained draws included this predictor; conditional inclusion estimates are unavailable.",
                                targets=[
                                    jasp.FootnoteTarget(row=row_idx, col="meanInc"),
                                    jasp.FootnoteTarget(row=row_idx, col="sdInc"),
                                ],
                            )
                        )
                    elif n_inc == 1:
                        row_d["meanInc"] = float(inc_draws[0])
                        row_d["sdInc"] = None
                        coef_fns.append(
                            jasp.Footnote(
                                id=f"fn_inc_one_{row_idx}",
                                text="Only one retained draw included this predictor; its conditional inclusion SD is unavailable.",
                                targets=[jasp.FootnoteTarget(row=row_idx, col="sdInc")],
                            )
                        )
                    else:
                        row_d["meanInc"] = float(np.mean(inc_draws))
                        row_d["sdInc"] = float(np.std(inc_draws, ddof=1))
                coef_rows.append(row_d)

            if bf_note is not None:
                msg, target_cols = bf_note
                coef_fns.append(
                    jasp.Footnote(
                        id=f"fn_coef_{row_idx}",
                        text=msg,
                        targets=[jasp.FootnoteTarget(row=row_idx, col=c) for c in target_cols],
                    )
                )

        report.table(
            f"{p}_coefficients",
            "Posterior Summary of Coefficients"
            if is_bsts_style
            else "Model-Averaged Coefficient Estimates",
            columns=coef_cols,
            rows=coef_rows,
            footnotes=coef_fns,
        )

        # Conditional Coefficient Table (`jaspTimeSeries` separate table mode)
        if opts.posterior_summary_conditional_estimates:
            cond_cols = [
                jasp.TableColumn(key="coef", label="Coefficients", type="string"),
                jasp.TableColumn(key="postIncP", label="P(incl|data)", type="number"),
                jasp.TableColumn(key="includedDraws", label="Included draws", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="lowerCri", label="Lower", type="number", overtitle=ci_pct_str),
                jasp.TableColumn(key="upperCri", label="Upper", type="number", overtitle=ci_pct_str),
            ]
            cond_rows: list[dict[str, Any]] = []
            cond_fns: list[jasp.Footnote] = [
                jasp.Footnote(
                    id="fn_cond_def",
                    text=(
                        "Estimates use only retained draws in which the predictor was included (its coefficient "
                        "was nonzero). These intervals describe coefficient uncertainty conditional on inclusion; "
                        "they do not measure evidence for inclusion."
                    ),
                ),
                jasp.Footnote(
                    id="fn_cond_warn",
                    text=(
                        "Conditional estimates may be unreliable when based on few included draws. "
                        "Included draws are MCMC draws, not independent observations."
                    ),
                ),
            ]
            if opts.dynamic_regression_component:
                cond_fns.append(
                    jasp.Footnote(
                        id="fn_cond_dyn",
                        text=(
                            "With dynamic regression, every predictor also has a time-varying effect. "
                            "Inclusion probabilities and Bayes factors concern only the constant (static) "
                            "coefficient: whether a predictor has a constant effect in addition to its "
                            "time-varying effect."
                        ),
                    )
                )

            for row_idx, j in enumerate(order_j):
                absorbed = absorbed_idx is not None and int(absorbed_idx) == j
                col_draws = beta_ret[:, j]
                inc_draws = col_draws[col_draws != 0.0]
                n_inc = int(len(inc_draws))
                if n_inc > 1:
                    q_c = r_quantile(inc_draws, [p_lo, p_hi], qtype=7)
                    lo_c, hi_c = float(q_c[0]), float(q_c[1])
                    sd_c: float | None = float(np.std(inc_draws, ddof=1))
                else:
                    lo_c, hi_c = None, None
                    sd_c = None
                mean_c: float | None = float(np.mean(inc_draws)) if n_inc > 0 else None

                cond_rows.append(
                    {
                        "coef": static_col_names[j],
                        "postIncP": None if absorbed else float(post_inc_all[j]),
                        "includedDraws": n_inc,
                        "mean": None if absorbed else mean_c,
                        "sd": None if absorbed else sd_c,
                        "lowerCri": None if absorbed else lo_c,
                        "upperCri": None if absorbed else hi_c,
                    }
                )
                if absorbed:
                    cond_fns.append(
                        jasp.Footnote(
                            id=f"fn_cond_abs_{row_idx}",
                            text=(
                                "The intercept is absorbed into the level component (local level, local linear "
                                "trend or semi-local linear trend), so its regression coefficient is zero in every "
                                "draw. Inclusion probabilities and conditional estimates do not apply; the "
                                "intercept's contribution is part of the level."
                            ),
                            targets=[
                                jasp.FootnoteTarget(row=row_idx, col=c)
                                for c in ("postIncP", "mean", "sd", "lowerCri", "upperCri")
                            ],
                        )
                    )
                elif n_inc == 0:
                    cond_fns.append(
                        jasp.Footnote(
                            id=f"fn_cond_zero_{row_idx}",
                            text="No retained draws included this predictor; conditional estimates are unavailable.",
                            targets=[
                                jasp.FootnoteTarget(row=row_idx, col=c)
                                for c in ("mean", "sd", "lowerCri", "upperCri")
                            ],
                        )
                    )
                elif n_inc == 1:
                    cond_fns.append(
                        jasp.Footnote(
                            id=f"fn_cond_one_{row_idx}",
                            text="Only one retained draw included this predictor; its conditional SD and credible interval are unavailable.",
                            targets=[
                                jasp.FootnoteTarget(row=row_idx, col=c)
                                for c in ("sd", "lowerCri", "upperCri")
                            ],
                        )
                    )

            report.table(
                f"{p}_coefficients_conditional",
                "Coefficient Estimates Conditional on Inclusion",
                columns=cond_cols,
                rows=cond_rows,
                footnotes=cond_fns,
            )

    need_states = bool(
        opts.aggregated_states_plot
        or opts.component_states_plot
        or opts.control_chart_plot
        or opts.control_chart_probabilistic_plot
        or opts.residual_plot
    )
    comp_names: list[str] = []
    comp_mats: list[np.ndarray] = []
    agg_state = np.empty((0, 0), dtype=np.float64)
    if need_states:
        comp_names, comp_mats, agg_state = extract_state_arrays(fit, burn)

    plot_ci = float(opts.aggregated_state_and_error_plots_ci_level)
    plot_q = ((1.0 - plot_ci) / 2.0, 1.0 - (1.0 - plot_ci) / 2.0)

    # State Plots
    if opts.aggregated_states_plot or opts.component_states_plot:
        state_rep = jasp.Report()
        if opts.aggregated_states_plot:
            mean_agg = np.mean(agg_state, axis=0)
            lo_agg, hi_agg = _col_quantiles(agg_state, plot_q)
            agg_chart = build_ribbon_line_chart(
                t_list,
                mean_agg,
                lo_agg,
                hi_agg,
                is_date,
                time_meta_dict,
                "Time",
                "State contribution",
                obs_y=y_list if opts.aggregated_states_plot_observations_shown else None,
                base_rids=base_rids if opts.aggregated_states_plot_observations_shown else None,
                width=560,
                height=320,
            )
            state_rep.plot(
                f"{p}_aggregated_state_plot", "Aggregated State", agg_chart, width=560, height=320
            )

        if opts.component_states_plot and comp_mats:
            comp_chart, comp_h = build_component_states_chart(
                comp_names, comp_mats, t_list, is_date, time_meta_dict, width=560, panel_height=190
            )
            state_rep.plot(
                f"{p}_component_states_plot", "Component States", comp_chart, width=560, height=comp_h
            )

        report.section(f"{p}_state_plots", "State Plots", state_rep.to_document().nodes)

    # Multi-step Prediction Plot
    if effective_horizon > 0:
        pred_out = predict_bsts_step(fit, effective_horizon, burn, int(opts.seed))
        if pred_out.get("error"):
            report.callout(
                f"{p}_pred_err", pred_out["error"], level="error", title="Prediction Plot"
            )
        else:
            pred_chart = build_bsts_prediction_chart(
                y_list, pred_out["prediction"], bool(opts.time), width=560, height=340
            )
            report.plot(f"{p}_prediction_plot", "Prediction Plot", pred_chart, width=560, height=340)

    # Control Charts
    if opts.control_chart_plot or opts.control_chart_probabilistic_plot:
        ctrl_rep = jasp.Report()
        raw_period = jasp.qml.unwrap_component_scalar(opts.control_chart_period_end)
        try:
            pf = float(raw_period)
        except (TypeError, ValueError):
            pf = math.nan
        if not math.isfinite(pf) or pf != math.floor(pf) or int(pf) < 2 or int(pf) > n_time:
            ctrl_rep.callout(
                f"{p}_control_err",
                f"Control period end must be a whole number of at least 2 and cannot exceed the number of time points ({n_time}).",
                level="error",
                title="Control Plots",
            )
        else:
            ctrl_end = int(pf)
            L = float(opts.control_chart_sigma_threshold)
            mean_agg = np.mean(agg_state, axis=0)
            lo_95, hi_95 = _col_quantiles(agg_state, (0.025, 0.975))
            ctrl_slice = mean_agg[:ctrl_end]
            state_mean = float(np.mean(ctrl_slice))
            state_sd = float(np.std(ctrl_slice, ddof=1))
            ul_state = state_mean + L * state_sd
            ll_state = state_mean - L * state_sd

            if opts.control_chart_plot:
                thr_chart = build_ribbon_line_chart(
                    t_list,
                    mean_agg,
                    lo_95,
                    hi_95,
                    is_date,
                    time_meta_dict,
                    "Time",
                    "State contribution",
                    hlines=(ul_state, ll_state),
                    width=560,
                    height=320,
                )
                ctrl_rep.plot(
                    f"{p}_control_threshold_plot",
                    "Threshold Plot",
                    thr_chart,
                    width=560,
                    height=320,
                )

                exceed_idx = np.flatnonzero(lo_95 > ul_state)
                if len(exceed_idx) > 0:
                    t_first = t_list[int(exceed_idx[0])]
                    t_str = jasp.epoch_to_display_utc(t_first) if is_date else f"{t_first:g}"
                    note_txt = (
                        f"The lower bound of the 95% state credible interval first exceeds the upper "
                        f"control limit ({L:g}\u03c3) at Time = {t_str}."
                    )
                else:
                    note_txt = (
                        f"The lower bound of the 95% state credible interval does not exceed the upper "
                        f"control limit ({L:g}\u03c3) at any time point."
                    )
                ctrl_rep.callout(
                    f"{p}_control_threshold_note",
                    note_txt,
                    level="info",
                    title="Control Limit Note",
                )

            if opts.control_chart_probabilistic_plot:
                exceed_probs = np.mean(agg_state > ul_state, axis=0)
                prob_chart = build_probability_control_chart(
                    t_list, exceed_probs, is_date, time_meta_dict, width=560, height=320
                )
                ctrl_rep.plot(
                    f"{p}_control_probability_plot",
                    "Probability Plot",
                    prob_chart,
                    width=560,
                    height=320,
                )

        report.section(f"{p}_control_plots", "Control Plots", ctrl_rep.to_document().nodes)

    # Error Plots
    if opts.residual_plot or opts.forecast_error_plot:
        err_rep = jasp.Report()
        if opts.residual_plot:
            # Match CRAN `bsts::residuals.bsts(object, burn)`:
            # `residuals <- t(t(state) - as.numeric(object$original.series))`
            y_arr = np.asarray(y_list, dtype=np.float64)[None, :]
            resid_mat = agg_state - y_arr
            valid_y = np.isfinite(y_arr[0])
            mean_r = np.full(n_time, np.nan, dtype=np.float64)
            if bool(np.any(valid_y)):
                mean_r[valid_y] = np.mean(resid_mat[:, valid_y], axis=0)
            lo_r, hi_r = _col_quantiles(resid_mat, plot_q)
            res_chart = build_ribbon_line_chart(
                t_list,
                mean_r,
                lo_r,
                hi_r,
                is_date,
                time_meta_dict,
                "Time",
                "Residual",
                width=560,
                height=320,
            )
            err_rep.plot(f"{p}_residual_plot", "Residual Plot", res_chart, width=560, height=320)

        if opts.forecast_error_plot:
            err_all = np.asarray(fit["one_step_prediction_errors"], dtype=np.float64).reshape(
                niter, n_time
            )
            err_ret = err_all[burn:, :]
            mean_e = np.mean(err_ret, axis=0)
            lo_e, hi_e = _col_quantiles(err_ret, plot_q)
            fe_chart = build_ribbon_line_chart(
                t_list,
                mean_e,
                lo_e,
                hi_e,
                is_date,
                time_meta_dict,
                "Time",
                "Forecast error",
                width=560,
                height=320,
            )
            err_rep.plot(
                f"{p}_forecast_error_plot", "Forecast Error Plot", fe_chart, width=560, height=320
            )

        report.section(f"{p}_error_plots", "Error Plots", err_rep.to_document().nodes)

    return report


@jasp.analysis("bayesianStateSpace")
def bayesian_state_space(data: jasp.Dataset, opts: BayesianStateSpaceOptions) -> jasp.Report:
    """Bayesian Gaussian State Space Models analysis (`jaspTimeSeriesNeo`)."""
    return run_bayesian_state_space(data, opts, coef_table_style="time_series")


__all__ = [
    "BayesianStateSpaceOptions",
    "BstsBaseOptions",
    "SeasonalitySpec",
    "bayesian_state_space",
    "build_bsts_design_matrix",
    "build_bsts_prediction_chart",
    "build_component_states_chart",
    "build_probability_control_chart",
    "build_ribbon_line_chart",
    "extract_state_arrays",
    "fit_bsts_step",
    "inclusion_bf_and_note",
    "predict_bsts_step",
    "prepare_bsts_series_step",
    "resolve_burn",
    "run_bayesian_state_space",
    "time_axis_encoding",
]
