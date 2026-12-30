"""Bayesian Gaussian State Space Models (`bayesianStateSpace`) for `jaspTimeSeriesNeo`.

Powered directly by `jaspbayes_rs` (`fit_bsts`, `predict_bsts`, `summarize_bsts`, `bsts_suggest_burn`)
with exact Durbin–Koopman simulation smoothing, collapsed `BoomSpikeSlab` SSVS regression,
clean CAS caching (burn-in, CI level, and plot toggles never refit MCMC), full D11 `_end` safety,
and theme-free Vega-Lite v6 charts.

Designed cleanly so `jasp-bsts` can share or re-export this core directly.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp
import jasp_graphs as jg
import jaspbayes_rs as jb
from jasp_stats import r_quantile

from ._common import (
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    column_meta_to_dict,
    epoch_to_display_utc,
    epoch_to_iso_utc,
    extract_qml_types,
    normalize_ci_level,
    prepare_time_series_step,
    series_to_numeric_float,
    time_axis_encoding,
    unwrap_component_scalar,
    unwrap_jasp_float,
    unwrap_qml,
)


# ── Options Model (1:1 parity with bayesianStateSpace.qml) ───────────────────


class SeasonalitySpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    name: str = ""
    number: int = Field(default=2, ge=2)
    duration: int = Field(default=1, ge=1)
    inverse_gamma_prior_sd: float | None = Field(default=0.01, alias="inverseGammaPriorSd")
    inverse_gamma_prior_n: float = Field(default=0.01, alias="inverseGammaPriorN")
    normal_prior_mean: float = Field(default=0.0, alias="normalPriorMean")
    normal_prior_sd: float | None = Field(default=0.01, alias="normalPriorSd")

    @field_validator("name", mode="before")
    @classmethod
    def _v_name(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("number", mode="before")
    @classmethod
    def _v_num(cls, v: Any) -> int:
        return max(2, coerce_int(v, default=2))

    @field_validator("duration", mode="before")
    @classmethod
    def _v_dur(cls, v: Any) -> int:
        return max(1, coerce_int(v, default=1))

    @field_validator("inverse_gamma_prior_sd", "normal_prior_sd", mode="before")
    @classmethod
    def _v_opt_sd(cls, v: Any) -> float | None:
        u = unwrap_component_scalar(v)
        if u is None or u == "":
            return None
        try:
            f = float(u)
            return f if (math.isfinite(f) and f > 0.0) else None
        except (TypeError, ValueError):
            return None

    @field_validator("inverse_gamma_prior_n", mode="before")
    @classmethod
    def _v_n(cls, v: Any) -> float:
        f = coerce_float(v, default=0.01)
        return f if (math.isfinite(f) and f > 0.0) else 0.01

    @field_validator("normal_prior_mean", mode="before")
    @classmethod
    def _v_mu(cls, v: Any) -> float:
        return coerce_float(v, default=0.0)


class BayesianStateSpaceOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    dependent: str = ""
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    covariates: list[str] = Field(default_factory=list)
    covariates_types: list[str] = Field(default_factory=list, alias="covariates.types")
    fixed_factors: list[str] = Field(default_factory=list, alias="fixedFactors")
    fixed_factors_types: list[str] = Field(default_factory=list, alias="fixedFactors.types")
    time: str = ""
    time_types: list[str] = Field(default_factory=list, alias="time.types")
    model_terms: list[dict[str, Any]] = Field(default_factory=list, alias="modelTerms")

    # Output
    posterior_summary_table: bool = Field(default=False, alias="posteriorSummaryTable")
    posterior_summary_conditional_estimates: bool = Field(
        default=False, alias="posteriorSummaryConditionalEstimates"
    )
    posterior_summary_ci_level: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="posteriorSummaryCiLevel"
    )
    expected_predictors: float = Field(default=1.0, alias="expectedPredictors")

    # Model Components
    autoregressive_component: bool = Field(default=False, alias="autoregressiveComponent")
    autoregressive_lag_selection_method: Literal["manual", "auto"] = Field(
        default="manual", alias="autoregressiveLagSelectionMethod"
    )
    autoregressive_lags: int = Field(default=1, ge=1, alias="autoregressiveLags")
    autoregressive_max_lags: int = Field(default=1, ge=1, alias="autoregressiveMaxLags")
    local_level_component: bool = Field(default=True, alias="localLevelComponent")
    local_linear_trend_component: bool = Field(default=False, alias="localLinearTrendComponent")
    semi_local_linear_trend_component: bool = Field(
        default=False, alias="semiLocalLinearTrendComponent"
    )
    dynamic_regression_component: bool = Field(default=False, alias="dynamicRegressionComponent")
    seasonalities: list[SeasonalitySpec] = Field(default_factory=list)

    # Child control names inside `seasonalities` ComponentsList rowComponent (for strict QML check)
    seas_name: str = Field(default="", alias="name")
    seas_number: int = Field(default=2, alias="number")
    seas_duration: float = Field(default=1.0, alias="duration")
    seas_ig_sd: float = Field(default=0.01, alias="inverseGammaPriorSd")
    seas_ig_n: float = Field(default=0.01, alias="inverseGammaPriorN")
    seas_norm_mean: float = Field(default=0.0, alias="normalPriorMean")
    seas_norm_sd: float = Field(default=0.01, alias="normalPriorSd")

    # Plots
    aggregated_state_and_error_plots_ci_level: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="aggregatedStateAndErrorPlotsCiLevel"
    )
    aggregated_states_plot: bool = Field(default=False, alias="aggregatedStatesPlot")
    aggregated_states_plot_observations_shown: bool = Field(
        default=False, alias="aggregatedStatesPlotObservationsShown"
    )
    component_states_plot: bool = Field(default=False, alias="componentStatesPlot")
    residual_plot: bool = Field(default=False, alias="residualPlot")
    forecast_error_plot: bool = Field(default=False, alias="forecastErrorPlot")
    prediction_horizon: int = Field(default=0, ge=0, alias="predictionHorizon")

    # Control charts
    control_chart_plot: bool = Field(default=False, alias="controlChartPlot")
    control_chart_period_end: Any = Field(default=100, alias="controlChartPeriodEnd")
    control_chart_sigma_threshold: float = Field(default=2.0, alias="controlChartSigmaThreshold")
    control_chart_probabilistic_plot: bool = Field(
        default=False, alias="controlChartProbabilisticPlot"
    )

    # Advanced / MCMC
    mcmc_draws: Any = Field(default=2000, alias="mcmcDraws")
    mcmc_timeout_seconds: float = Field(default=120.0, alias="mcmcTimeoutSeconds")
    burnin_method: Literal["auto", "manual"] = Field(default="auto", alias="burninMethod")
    burnin_automatic_proportion: Any = Field(default=0.1, alias="burninAutomaticProportion")
    burnin_manual_draws: Any = Field(default=0, alias="burninManualDraws")
    seed: int = Field(default=1)

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        for key, tkey in (
            ("dependent", "dependent.types"),
            ("covariates", "covariates.types"),
            ("fixedFactors", "fixedFactors.types"),
            ("time", "time.types"),
        ):
            if key in out and tkey not in out and tkey.replace(".", "_") not in out:
                t = extract_qml_types(out[key])
                if t:
                    out[tkey] = t
        return out

    @field_validator(
        "dependent_types",
        "covariates",
        "covariates_types",
        "fixed_factors",
        "fixed_factors_types",
        "time_types",
        mode="before",
    )
    @classmethod
    def _v_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator("dependent", "time", "seas_name", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("autoregressive_lags", "autoregressive_max_lags", mode="before")
    @classmethod
    def _v_pos_int(cls, v: Any) -> int:
        return max(1, coerce_int(v, default=1))

    @field_validator("prediction_horizon", "seed", mode="before")
    @classmethod
    def _v_nonneg_int(cls, v: Any) -> int:
        return max(0, coerce_int(v, default=0))

    @field_validator("expected_predictors", "control_chart_sigma_threshold", "mcmc_timeout_seconds", mode="before")
    @classmethod
    def _v_flt(cls, v: Any) -> float:
        return coerce_float(v, default=1.0)

    @field_validator("posterior_summary_ci_level", "aggregated_state_and_error_plots_ci_level", mode="before")
    @classmethod
    def _v_ci(cls, v: Any) -> float:
        return normalize_ci_level(v, default=0.95)

    @field_validator("seasonalities", mode="before")
    @classmethod
    def _v_seas(cls, v: Any) -> list[dict[str, Any]]:
        u = unwrap_qml(v)
        if not isinstance(u, list):
            return []
        return [item for item in u if isinstance(item, dict)]

    @field_validator("model_terms", mode="before")
    @classmethod
    def _v_terms(cls, v: Any) -> list[dict[str, Any]]:
        u = unwrap_qml(v)
        if not isinstance(u, list):
            return []
        out: list[dict[str, Any]] = []
        for el in u:
            item = unwrap_qml(el)
            if isinstance(item, dict):
                comps = coerce_str_list(item.get("components"))
                if comps:
                    out.append({"components": comps, "isNuisance": coerce_bool(item.get("isNuisance"), False)})
            elif isinstance(item, str) and item:
                out.append({"components": [item], "isNuisance": False})
            elif isinstance(item, list):
                comps = coerce_str_list(item)
                if comps:
                    out.append({"components": comps, "isNuisance": False})
        return out


# ── Design Matrix Builder (R `model.matrix` Treatment Coding + D11-Safe) ─────


def _format_level(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return str(int(fv)) if (math.isfinite(fv) and fv.is_integer()) else str(fv)
    return str(val)


def _build_bsts_design_matrix(
    df: pl.DataFrame,
    terms: Sequence[dict[str, Any]],
    covariates: Sequence[str],
    fixed_factors: Sequence[str],
    disp_map: dict[str, str],
    metas: dict[str, jasp.ColumnMeta],
) -> dict[str, Any]:
    """Build R-compatible treatment-coded static design matrix with exact `isNuisance` column flags."""
    n = df.height
    fac_set = set(fixed_factors)

    # Validate covariates & fixed factors have no missing/non-numeric values (matching .bstsErrorHandling)
    cov_numeric: dict[str, np.ndarray] = {}
    missing_covs: list[str] = []
    nonnum_covs: list[str] = []
    for cv in covariates:
        raw_s = df.get_column(cv)
        num_s = series_to_numeric_float(raw_s, metas.get(cv))
        raw_null = raw_s.is_null().to_numpy()
        num_vals = num_s.to_numpy().astype(np.float64)
        num_bad = ~np.isfinite(num_vals)
        if bool(np.any(num_bad & raw_null)):
            missing_covs.append(disp_map.get(cv, jg.decode_label(cv)))
        if bool(np.any(num_bad & (~raw_null))):
            nonnum_covs.append(disp_map.get(cv, jg.decode_label(cv)))
        cov_numeric[cv] = num_vals

    err_msgs: list[str] = []
    if missing_covs:
        err_msgs.append(
            f"The following covariates contain missing values: {', '.join(missing_covs)}. "
            "Resolve the missing values before fitting the model."
        )
    if nonnum_covs:
        err_msgs.append(
            f"The following covariates contain values that cannot be interpreted as numbers: "
            f"{', '.join(nonnum_covs)}. Covariates must be numeric. For categorical predictors, use Fixed Factors."
        )
    if err_msgs:
        return {"error": "\n\n".join(err_msgs)}

    # Factor levels in exact JASP order (`jasp.factor_levels` preserves `pl.Enum` order!)
    fac_levels: dict[str, list[str]] = {}
    fac_str_vals: dict[str, list[str]] = {}
    missing_facs: list[str] = []
    for fv in fixed_factors:
        s = df.get_column(fv)
        if s.null_count() > 0:
            missing_facs.append(disp_map.get(fv, jg.decode_label(fv)))
            continue
        obs_levels = jasp.factor_levels(s, observed_only=True)
        fac_levels[fv] = obs_levels
        fac_str_vals[fv] = [_format_level(v) for v in s.to_list()]
    if missing_facs:
        return {
            "error": (
                f"The following fixed factors contain missing values: {', '.join(missing_facs)}. "
                "Resolve the missing values before fitting the model."
            )
        }

    # Assemble columns: intercept first, then each term in order
    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    col_names: list[str] = ["(Intercept)"]
    null_flags: list[bool] = [False]
    is_intercept_col: list[bool] = [True]

    for term in terms:
        comps: list[str] = list(term["components"])
        is_nuis = bool(term.get("isNuisance", False))
        # Build per-component basis vectors
        comp_bases: list[list[tuple[str, np.ndarray]]] = []
        for v in comps:
            lbl = disp_map.get(v, jg.decode_label(v))
            if v in fac_set:
                lvls = fac_levels.get(v, [])
                if len(lvls) < 2:
                    comp_bases = []
                    break
                vals_s = fac_str_vals[v]
                # Treatment contrast: drop first level (reference level)
                basis = [
                    (f"{lbl} ({lv})", np.array([1.0 if x == lv else 0.0 for x in vals_s], dtype=np.float64))
                    for lv in lvls[1:]
                ]
                comp_bases.append(basis)
            elif v in cov_numeric:
                comp_bases.append([(lbl, cov_numeric[v])])
            else:
                return {"error": f"Model term variable '{lbl}' is not in covariates or fixed factors."}

        if not comp_bases:
            continue

        for combo in itertools.product(*comp_bases):
            name = " * ".join(nm for nm, _ in combo)
            vec = np.ones(n, dtype=np.float64)
            for _, arr in combo:
                vec = vec * arr
            cols.append(vec)
            col_names.append(name)
            null_flags.append(is_nuis)
            is_intercept_col.append(False)

    X = np.column_stack(cols)
    return {
        "error": None,
        "X": X,
        "col_names": col_names,
        "null_flags": null_flags,
        "is_intercept_col": is_intercept_col,
    }


# ── Cached @jasp.step Workers ────────────────────────────────────────────────


@jasp.step(cache="auto")
def fit_bsts_step(
    y_list: list[float],
    x_static_flat: list[float] | None,
    k_static: int,
    static_col_names: list[str] | None,
    x_dyn_flat: list[float] | None,
    k_dyn: int,
    component_specs: list[dict[str, Any]],
    prior_inclusion_probs: list[float] | None,
    expected_predictors: float,
    mcmc_draws: int,
    mcmc_timeout_seconds: float,
    seed: int,
) -> dict[str, Any]:
    """Fit BSTS model once via `jaspbayes_rs.fit_bsts` (independent of burn-in, CI, and plot toggles)."""
    y_opt: list[float | None] = [None if (v is None or not math.isfinite(v)) else float(v) for v in y_list]

    specs = [dict(c) for c in component_specs]
    if x_dyn_flat is not None and k_dyn > 0:
        specs.append(
            {
                "type": "dynamic_regression",
                "name": "dynamic",
                "x_dynamic": x_dyn_flat,
                "k_dyn": k_dyn,
            }
        )

    def _progress_cb(done: int, total: int, phase: str) -> bool:
        jasp.check_cancelled()
        return True

    timeout_arg = float(mcmc_timeout_seconds) if (math.isfinite(mcmc_timeout_seconds) and mcmc_timeout_seconds > 0.0) else None
    try:
        fit = jb.fit_bsts(
            y=y_opt,
            components=specs,
            x_static=x_static_flat,
            k_static=k_static,
            static_col_names=static_col_names,
            niter=mcmc_draws,
            seed=seed,
            timeout_seconds=timeout_arg,
            expected_model_size=expected_predictors,
            prior_inclusion_probabilities=prior_inclusion_probs,
            remove_intercept_ambiguity=True,
            horizon=0,
            burn=0,
            progress_callback=_progress_cb,
        )
    except jasp.CancelledError:
        raise
    except Exception as exc:
        return {"error": f"Model estimation failed.\n\n{exc}"}

    return {"error": None, "fit": fit}


@jasp.step(cache="auto")
def predict_bsts_step(
    fit_dict: dict[str, Any],
    horizon: int,
    burn: int,
    seed: int,
) -> dict[str, Any]:
    """Multi-step posterior predictive simulation via `jaspbayes_rs.predict_bsts`."""
    try:
        pred = jb.predict_bsts(
            fit_dict,
            horizon=horizon,
            burn=burn,
            quantiles=(0.025, 0.975),
            seed=seed,
        )
    except Exception as exc:
        return {"error": f"Prediction failed: {exc}"}
    return {"error": None, "prediction": pred}


# ── Exact Burn-in & Inclusion BF Helpers ─────────────────────────────────────


def _resolve_burn(fit: dict[str, Any], opts: BayesianStateSpaceOptions) -> tuple[int | None, str | None]:
    niter = int(fit["niter"])
    if niter < 1:
        return None, "No completed MCMC draws are available for burn-in selection."

    if opts.burnin_method == "auto":
        prop_raw = unwrap_component_scalar(opts.burnin_automatic_proportion)
        try:
            prop = float(prop_raw)
        except (TypeError, ValueError):
            prop = math.nan
        if not math.isfinite(prop) or prop <= 0.0 or prop > 1.0:
            return None, (
                "The automatic burn-in proportion must be greater than 0 and at most 1. "
                "To discard no draws, select manual burn-in and enter 0."
            )
        ll = fit["log_likelihood"]
        if round(prop * len(ll)) < 1:
            return None, (
                "Automatic burn-in needs a larger tail proportion or more completed MCMC draws. "
                "Alternatively, select manual burn-in."
            )
        burn = int(jb.bsts_suggest_burn(ll, prop))
    else:
        raw_b = unwrap_component_scalar(opts.burnin_manual_draws)
        try:
            bf = float(raw_b)
        except (TypeError, ValueError):
            bf = math.nan
        if not math.isfinite(bf) or bf < 0.0 or bf != math.floor(bf) or int(bf) >= niter:
            return None, (
                f"Burn-in must be a whole number between 0 and {niter - 1}, "
                f"leaving at least one of the {niter} completed MCMC draws."
            )
        burn = int(bf)

    if burn < 0 or burn >= niter:
        return None, (
            f"Burn-in must be a whole number between 0 and {niter - 1}, "
            f"leaving at least one of the {niter} completed MCMC draws."
        )
    return burn, None


def _inclusion_bf_and_note(
    *,
    absorbed: bool,
    prior_inc: float,
    post_inc: float,
    n_retained: int,
    in_null_model: bool,
    null_model_intercept: bool,
) -> tuple[float | None, tuple[str, list[str]] | None]:
    """Compute inclusion Bayes factor and exact cell-targeted footnote matching `bayesianStateSpace.R`."""
    all_num_cols = ["priorIncP", "postIncP", "BFinc", "mean", "sd", "lowerCri", "upperCri"]
    if absorbed:
        return (
            None,
            (
                "The intercept is absorbed into the level component (local level, local linear trend or "
                "semi-local linear trend), so its regression coefficient is zero in every draw. Inclusion "
                "probabilities, the inclusion Bayes factor and coefficient estimates do not apply; the "
                "intercept's contribution is part of the level.",
                all_num_cols,
            ),
        )
    if null_model_intercept:
        return (
            None,
            (
                "Without a level component (local level, local linear trend or semi-local linear trend), "
                "the intercept is part of the null model, as in Bayesian linear regression: it is included "
                "in every model (prior inclusion probability 1) and has no inclusion Bayes factor. The "
                "inclusion Bayes factors of the predictors compare models that all include it.",
                ["BFinc"],
            ),
        )
    if not math.isfinite(prior_inc) or prior_inc <= 0.0:
        return (
            None,
            (
                "The prior inclusion probability is 0 because this column is zero in every observation "
                "(e.g., an empty combination of factor levels), so the predictor is excluded from every "
                "model and no inclusion Bayes factor is defined.",
                ["BFinc"],
            ),
        )
    if in_null_model:
        return (
            None,
            (
                "This predictor is added to the null model, so it is included in every model (prior inclusion "
                "probability 1) and has no inclusion Bayes factor. The inclusion Bayes factors of the other "
                "predictors compare models with and without them, all including this predictor.",
                ["BFinc"],
            ),
        )
    if prior_inc >= 1.0:
        return (
            None,
            (
                "The prior inclusion probability is 1, so the predictor is included in every model and no "
                "inclusion Bayes factor is defined. Lower the expected number of predictors to obtain one.",
                ["BFinc"],
            ),
        )
    if post_inc >= 1.0:
        return (
            None,
            (
                f"All {n_retained} retained draws included this predictor, so its posterior inclusion "
                "probability is estimated as 1 and the inclusion Bayes factor cannot be estimated. "
                "More MCMC draws may help.",
                ["BFinc"],
            ),
        )
    if post_inc <= 0.0:
        return (
            None,
            (
                f"None of the {n_retained} retained draws included this predictor, so its posterior inclusion "
                "probability is estimated as 0 and the inclusion Bayes factor cannot be estimated. "
                "More MCMC draws may help.",
                ["BFinc"],
            ),
        )
    bf = (post_inc / (1.0 - post_inc)) / (prior_inc / (1.0 - prior_inc))
    return float(bf), None


def _extract_state_arrays(fit: dict[str, Any], burn: int) -> tuple[list[str], list[np.ndarray], np.ndarray]:
    """Extract per-component `(M_ret, T)` arrays and summed aggregated state `(M_ret, T)`."""
    niter = int(fit["niter"])
    n_time = int(fit["n_time"])
    comp_draws = fit["component_draws"]
    raw_contribs = fit["state_contributions"]  # list of (name, flat [niter * n_time])

    raw_names = [str(nm) for nm, _ in raw_contribs]
    # Disambiguate duplicate component names (e.g. multiple "trend" components) matching bayesianStateSpace.R
    type_pretty = {
        "local_level": "Local level",
        "local_linear_trend": "Local linear trend",
        "semilocal_linear_trend": "Semi-local linear trend",
    }
    counts: dict[str, int] = {}
    for nm in raw_names:
        counts[nm] = counts.get(nm, 0) + 1

    pretty_names: list[str] = []
    seen_final: dict[str, int] = {}
    for idx, nm in enumerate(raw_names):
        cand = nm
        if counts.get(nm, 0) > 1 and idx < len(comp_draws):
            ctype = str(comp_draws[idx].get("type", ""))
            cand = type_pretty.get(ctype, nm)
        c_num = seen_final.get(cand, 0)
        seen_final[cand] = c_num + 1
        pretty_names.append(cand if c_num == 0 else f"{cand} {c_num}")

    comp_mats: list[np.ndarray] = []
    for _, flat in raw_contribs:
        mat = np.asarray(flat, dtype=np.float64).reshape(niter, n_time)[burn:, :]
        comp_mats.append(mat)

    agg = np.sum(comp_mats, axis=0) if comp_mats else np.zeros((niter - burn, n_time), dtype=np.float64)
    return pretty_names, comp_mats, agg


def _col_quantiles(mat: np.ndarray, probs: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Compute column-wise R Type-7 quantiles across MCMC draws `(M_ret, T)`."""
    n_time = mat.shape[1]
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


# ── Theme-Free Vega-Lite v6 Plot Builders ────────────────────────────────────


def _build_ribbon_line_chart(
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
) -> alt.Chart:
    rows: list[dict[str, Any]] = []
    for idx, (tv, mv, lv, hv) in enumerate(zip(t_list, mean_arr.tolist(), lo_arr.tolist(), hi_arr.tolist())):
        t_val: Any = epoch_to_iso_utc(tv) if is_date else float(tv)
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

    all_y = [v for v in mean_arr.tolist() + lo_arr.tolist() + hi_arr.tolist() if math.isfinite(v)]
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
            order=alt.Order("step:Q"),
        ),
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
        ),
    ]

    if hlines:
        hl_df = pl.DataFrame({"y_hl": [float(v) for v in hlines if math.isfinite(v)]})
        layers.append(
            alt.Chart(hl_df)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.2, opacity=0.75, clip=True)
            .encode(y=alt.Y("y_hl:Q", title=y_label, scale=y_scale))
        )

    if obs_y is not None and base_rids is not None:
        pt_rows = [
            {
                "_row_id": int(rid),
                "t": epoch_to_iso_utc(tv) if is_date else float(tv),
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


def _build_component_states_chart(
    comp_names: list[str],
    comp_mats: list[np.ndarray],
    t_list: list[float],
    is_date: bool,
    time_meta: dict[str, Any] | None,
    width: int = 560,
    panel_height: int = 190,
) -> tuple[alt.Chart, int]:
    """Build vertically concatenated component state plots with independent y-scales."""
    panels: list[alt.Chart] = []
    for nm, mat in zip(comp_names, comp_mats):
        mean_v = np.mean(mat, axis=0)
        lo_v, hi_v = _col_quantiles(mat, (0.025, 0.975))
        ch = _build_ribbon_line_chart(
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
        ).properties(title=nm)
        panels.append(ch)
    if len(panels) == 1:
        return panels[0], panel_height + 40
    combined = alt.vconcat(*panels, spacing=14).resolve_scale(y="independent")
    return combined, len(panels) * (panel_height + 40)


def _build_bsts_prediction_chart(
    y_orig: list[float],
    pred: dict[str, Any],
    has_time_assigned: bool,
    width: int = 560,
    height: int = 340,
) -> alt.Chart:
    n_obs = len(y_orig)
    h = int(pred["horizon"])
    x_title = "Observation step" if has_time_assigned else "Time"

    obs_rows = [
        {"step": i, "t": float(i + 1), "y": float(v) if math.isfinite(v) else None, "series": "Observed"}
        for i, v in enumerate(y_orig)
    ]
    fc_rows = [
        {
            "step": n_obs + j,
            "t": float(n_obs + j + 1),
            "y": float(m_v),
            "lo": float(lo_v),
            "hi": float(hi_v),
            "series": "Predicted",
        }
        for j, (m_v, lo_v, hi_v) in enumerate(zip(pred["mean"], pred["lower"], pred["upper"]))
    ]
    line_df = pl.DataFrame(
        obs_rows + [{"step": r["step"], "t": r["t"], "y": r["y"], "series": r["series"]} for r in fc_rows],
        schema={"step": pl.Int64, "t": pl.Float64, "y": pl.Float64, "series": pl.String},
    )
    rib_df = pl.DataFrame(fc_rows)
    cut_df = pl.DataFrame({"x_cut": [float(n_obs)]})

    all_y = [v for v in y_orig if math.isfinite(v)] + list(pred["lower"]) + list(pred["upper"]) + list(pred["mean"])
    y_lo, y_hi = float(min(all_y)), float(max(all_y))
    y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    y_scale = alt.Scale(domain=[y_lo - y_pad, y_hi + y_pad], zero=False)
    x_scale = alt.Scale(zero=False)
    y_title = "Observed and predicted values"
    color_enc = alt.Color(
        "series:N",
        title="Series",
        scale=alt.Scale(domain=["Observed", "Predicted"]),
        legend=alt.Legend(title="Series"),
    )

    ribbon = (
        alt.Chart(rib_df)
        .mark_area(opacity=0.28, clip=True)
        .encode(
            x=alt.X("t:Q", title=x_title, scale=x_scale),
            y=alt.Y("lo:Q", title=y_title, scale=y_scale),
            y2="hi:Q",
        )
    )
    divider = (
        alt.Chart(cut_df)
        .mark_rule(strokeDash=[5, 4], opacity=0.7, clip=True)
        .encode(x=alt.X("x_cut:Q", title=x_title, scale=x_scale))
    )
    line = (
        alt.Chart(line_df)
        .mark_line(strokeWidth=1.8, clip=True)
        .encode(
            x=alt.X("t:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            color=color_enc,
            order=alt.Order("step:Q"),
            tooltip=[
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("t:Q", format=".0f", title=x_title),
                alt.Tooltip("y:Q", format=".4f", title="Value"),
            ],
        )
    )
    return (
        alt.layer(ribbon, divider, line)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=width, height=height)
    )


def _build_probability_control_chart(
    t_list: list[float],
    probs: np.ndarray,
    is_date: bool,
    time_meta: dict[str, Any] | None,
    width: int = 560,
    height: int = 320,
) -> alt.Chart:
    rows = [
        {
            "step": idx,
            "t": epoch_to_iso_utc(tv) if is_date else float(tv),
            "prob": float(pv),
        }
        for idx, (tv, pv) in enumerate(zip(t_list, probs.tolist()))
    ]
    df = pl.DataFrame(rows)
    x_enc, x_tt = time_axis_encoding("t", "Time", is_date, time_meta)
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=1.8, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("prob:Q", title="Probability", scale=alt.Scale(domain=[0.0, 1.0], zero=True)),
            order=alt.Order("step:Q"),
            tooltip=[x_tt, alt.Tooltip("prob:Q", format=".4f", title="Probability")],
        )
        .properties(width=width, height=height)
    )


# ── Main @jasp.analysis Entry Point ──────────────────────────────────────────


@jasp.analysis("bayesianStateSpace")
def bayesian_state_space(data: jasp.Dataset, opts: BayesianStateSpaceOptions) -> jasp.Report:
    """Bayesian Gaussian State Space Model powered by `jaspbayes_rs`."""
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
        report.table("bsts_model_summary", "Model Summary", columns=summary_cols, rows=[])
        return report

    # Validate MCMC draws
    raw_draws = unwrap_component_scalar(opts.mcmc_draws)
    try:
        draws_f = float(raw_draws)
    except (TypeError, ValueError):
        draws_f = math.nan
    if not math.isfinite(draws_f) or draws_f < 1.0 or draws_f != math.floor(draws_f):
        report.callout(
            "bsts_draws_err",
            "Desired MCMC draws must be a positive whole number.",
            level="error",
            title="Bayesian State Space",
        )
        return report
    mcmc_draws = int(draws_f)

    # Project needed columns cleanly
    proj_cols = list(
        dict.fromkeys([c for c in [opts.dependent, opts.time, *opts.covariates, *opts.fixed_factors] if c])
    )
    sub = data.select(proj_cols)
    disp_map = {c: data.display_name(c) for c in proj_cols}
    metas = {c: data.column_meta(c) for c in proj_cols}
    time_meta_obj = metas.get(opts.time) if opts.time else None
    time_meta_dict = (
        column_meta_to_dict(time_meta_obj)
        if (time_meta_obj is not None and time_meta_obj.data_type in ("date", "datetime"))
        else None
    )

    # Shared Time interpretation & stable sorting (BSTS has no analysis-level filter)
    prep = prepare_time_series_step(
        sub,
        opts.dependent,
        opts.time,
        False,
        "row",
        "",
        "",
        "",
        "",
        "",
        "",
    )
    for note in prep.get("notes") or []:
        report.callout(
            note["id"],
            note["text"],
            level=note.get("level", "info"),  # type: ignore[arg-type]
            title=note.get("title"),
        )

    if prep.get("error"):
        report.callout("bsts_prep_err", prep["error"], level="error", title="Bayesian State Space")
        return report
    if prep.get("empty"):
        report.callout("bsts_empty", "No observations available.", level="warning", title="Bayesian State Space")
        return report

    y_list: list[float] = prep["y"]
    t_list: list[float] = prep["t"]
    is_date: bool = prep["is_date"]
    base_rids: list[int] = prep["base_rids"]
    orig_positions: list[int] = prep["orig_positions"]

    n_obs_y = sum(1 for v in y_list if math.isfinite(v))
    if (opts.local_level_component or opts.semi_local_linear_trend_component) and n_obs_y < 2:
        report.callout(
            "bsts_obs_err",
            "At least two observed values of the dependent variable are required to initialize a local level or semilocal trend component.",
            level="error",
            title="Bayesian State Space",
        )
        return report
    if n_obs_y < 2:
        report.callout(
            "bsts_obs_err",
            "At least two observed values of the dependent variable are required.",
            level="error",
            title="Bayesian State Space",
        )
        return report

    # Assemble state components matching exact order in bayesianStateSpace.R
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
        if seas.name.strip():
            sc["name"] = seas.name.strip()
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

    # Static & dynamic regression design matrices (if covariates or fixedFactors assigned)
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
        # Default modelTerms to all assigned main effects if none explicitly provided
        terms = opts.model_terms or [
            {"components": [v], "isNuisance": False} for v in [*opts.covariates, *opts.fixed_factors]
        ]
        # Reorder full DataFrame to match the time-ordered `orig_positions`
        df_full = sub.to_polars()
        df_ordered = df_full[orig_positions]
        dm = _build_bsts_design_matrix(
            df_ordered, terms, opts.covariates, opts.fixed_factors, disp_map, metas
        )
        if dm.get("error"):
            report.callout("bsts_cov_err", dm["error"], level="error", title="Bayesian State Space")
            return report

        if not math.isfinite(opts.expected_predictors) or opts.expected_predictors <= 0.0:
            report.callout(
                "bsts_exp_err",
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
            X_dyn = X[:, 1:]  # exclude intercept column
            k_dyn = int(X_dyn.shape[1])
            x_dyn_flat = X_dyn.ravel(order="C").tolist()

    # Step 1 (CAS-cached): Fit BSTS model once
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
        report.callout("bsts_fit_err", fit_out["error"], level="error", title="Bayesian State Space")
        return report

    fit: dict[str, Any] = fit_out["fit"]

    # Resolve burn-in (pure post-processing — hits CAS on fit!)
    burn, burn_err = _resolve_burn(fit, opts)
    if burn_err is not None or burn is None:
        report.callout("bsts_burn_err", burn_err or "Invalid burn-in.", level="error", title="Burn-in")
        return report

    niter = int(fit["niter"])
    n_time = int(fit["n_time"])

    # Table 1: Model Summary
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
        "bsts_model_summary",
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
        # Sort descending by posterior inclusion probability (stable tie-breaking)
        order_j = sorted(range(k_static), key=lambda j: (-float(post_inc_all[j]), j))

        coef_cols = [
            jasp.TableColumn(key="coef", label="Coefficients", type="string"),
            jasp.TableColumn(key="priorIncP", label="P(incl)", type="number"),
            jasp.TableColumn(key="postIncP", label="P(incl|data)", type="number"),
            jasp.TableColumn(key="BFinc", label="BF\u1d62\u2099\u1d9c\u2097", type="number"),
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
            jasp.TableColumn(key="lowerCri", label="Lower", type="number", overtitle=ci_pct_str),
            jasp.TableColumn(key="upperCri", label="Upper", type="number", overtitle=ci_pct_str),
        ]
        coef_rows: list[dict[str, Any]] = []
        coef_fns: list[jasp.Footnote] = [
            jasp.Footnote(
                id="fn_avg",
                text="Estimates include all retained draws, including zeros when a predictor was excluded.",
            )
        ]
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
            null_int = bool(null_model_intercept_cols[j]) if j < len(null_model_intercept_cols) else False

            bf_val, bf_note = _inclusion_bf_and_note(
                absorbed=absorbed,
                prior_inc=p_inc,
                post_inc=q_inc,
                n_retained=n_ret,
                in_null_model=in_null,
                null_model_intercept=null_int,
            )
            if absorbed:
                coef_rows.append(
                    {
                        "coef": static_col_names[j],
                        "priorIncP": None,
                        "postIncP": None,
                        "BFinc": None,
                        "mean": None,
                        "sd": None,
                        "lowerCri": None,
                        "upperCri": None,
                    }
                )
            else:
                q_vals = r_quantile(col_draws, [p_lo, p_hi], qtype=7)
                sd_v = float(np.std(col_draws, ddof=1)) if n_ret > 1 else math.nan
                coef_rows.append(
                    {
                        "coef": static_col_names[j],
                        "priorIncP": p_inc,
                        "postIncP": q_inc,
                        "BFinc": bf_val,
                        "mean": float(np.mean(col_draws)),
                        "sd": sd_v,
                        "lowerCri": float(q_vals[0]),
                        "upperCri": float(q_vals[1]),
                    }
                )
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
            "bsts_coefficients",
            "Model-Averaged Coefficient Estimates",
            columns=coef_cols,
            rows=coef_rows,
            footnotes=coef_fns,
        )

        # Conditional Coefficient Table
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
                "bsts_coefficients_conditional",
                "Coefficient Estimates Conditional on Inclusion",
                columns=cond_cols,
                rows=cond_rows,
                footnotes=cond_fns,
            )

    # Extract state arrays once if needed by State Plots, Control Plots, or Residual Plot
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
        comp_names, comp_mats, agg_state = _extract_state_arrays(fit, burn)

    plot_ci = float(opts.aggregated_state_and_error_plots_ci_level)
    plot_q = ((1.0 - plot_ci) / 2.0, 1.0 - (1.0 - plot_ci) / 2.0)

    # State Plots
    if opts.aggregated_states_plot or opts.component_states_plot:
        state_rep = jasp.Report()
        if opts.aggregated_states_plot:
            mean_agg = np.mean(agg_state, axis=0)
            lo_agg, hi_agg = _col_quantiles(agg_state, plot_q)
            agg_chart = _build_ribbon_line_chart(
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
            state_rep.plot("bsts_aggregated_state_plot", "Aggregated State", agg_chart, width=560, height=320)

        if opts.component_states_plot and comp_mats:
            comp_chart, comp_h = _build_component_states_chart(
                comp_names, comp_mats, t_list, is_date, time_meta_dict, width=560, panel_height=190
            )
            state_rep.plot("bsts_component_states_plot", "Component States", comp_chart, width=560, height=comp_h)

        report.section("bsts_state_plots", "State Plots", state_rep.to_document().nodes)

    # Multi-step Prediction Plot
    if effective_horizon > 0:
        pred_out = predict_bsts_step(fit, effective_horizon, burn, int(opts.seed))
        if pred_out.get("error"):
            report.callout("bsts_pred_err", pred_out["error"], level="error", title="Prediction Plot")
        else:
            pred_chart = _build_bsts_prediction_chart(
                y_list, pred_out["prediction"], bool(opts.time), width=560, height=340
            )
            report.plot("bsts_prediction_plot", "Prediction Plot", pred_chart, width=560, height=340)

    # Control Charts
    if opts.control_chart_plot or opts.control_chart_probabilistic_plot:
        ctrl_rep = jasp.Report()
        raw_period = unwrap_component_scalar(opts.control_chart_period_end)
        try:
            pf = float(raw_period)
        except (TypeError, ValueError):
            pf = math.nan
        if not math.isfinite(pf) or pf != math.floor(pf) or int(pf) < 2 or int(pf) > n_time:
            ctrl_rep.callout(
                "bsts_control_err",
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
                thr_chart = _build_ribbon_line_chart(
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
                ctrl_rep.plot("bsts_control_threshold_plot", "Threshold Plot", thr_chart, width=560, height=320)

                exceed_idx = np.flatnonzero(lo_95 > ul_state)
                if len(exceed_idx) > 0:
                    t_first = t_list[int(exceed_idx[0])]
                    t_str = epoch_to_display_utc(t_first) if is_date else f"{t_first:g}"
                    note_txt = (
                        f"The lower bound of the 95% state credible interval first exceeds the upper "
                        f"control limit ({L:g}\u03c3) at Time = {t_str}."
                    )
                else:
                    note_txt = (
                        f"The lower bound of the 95% state credible interval does not exceed the upper "
                        f"control limit ({L:g}\u03c3) at any time point."
                    )
                ctrl_rep.callout("bsts_control_threshold_note", note_txt, level="info", title="Control Limit Note")

            if opts.control_chart_probabilistic_plot:
                exceed_probs = np.mean(agg_state > ul_state, axis=0)
                prob_chart = _build_probability_control_chart(
                    t_list, exceed_probs, is_date, time_meta_dict, width=560, height=320
                )
                ctrl_rep.plot("bsts_control_probability_plot", "Probability Plot", prob_chart, width=560, height=320)

        report.section("bsts_control_plots", "Control Plots", ctrl_rep.to_document().nodes)

    # Error Plots
    if opts.residual_plot or opts.forecast_error_plot:
        err_rep = jasp.Report()
        if opts.residual_plot:
            y_arr = np.asarray(y_list, dtype=np.float64)[None, :]
            resid_mat = y_arr - agg_state
            mean_r = np.nanmean(resid_mat, axis=0)
            lo_r, hi_r = _col_quantiles(resid_mat, plot_q)
            res_chart = _build_ribbon_line_chart(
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
            err_rep.plot("bsts_residual_plot", "Residual Plot", res_chart, width=560, height=320)

        if opts.forecast_error_plot:
            err_all = np.asarray(fit["one_step_prediction_errors"], dtype=np.float64).reshape(niter, n_time)
            err_ret = err_all[burn:, :]
            mean_e = np.mean(err_ret, axis=0)
            lo_e, hi_e = _col_quantiles(err_ret, plot_q)
            fe_chart = _build_ribbon_line_chart(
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
            err_rep.plot("bsts_forecast_error_plot", "Forecast Error Plot", fe_chart, width=560, height=320)

        report.section("bsts_error_plots", "Error Plots", err_rep.to_document().nodes)

    return report
