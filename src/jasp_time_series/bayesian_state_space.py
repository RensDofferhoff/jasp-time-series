"""Bayesian Gaussian State Space Models (`bayesianStateSpace`) for `jaspTimeSeriesNeo`.

Delegates the shared BSTS workflow, CAS-cached `@jasp.step` workers, D11 `_end` token
hygiene, and theme-free Vega-Lite v6 charts directly to `jasp_bayes.bsts` (powered by
pure-Rust `jaspbayes_rs`).
"""

from __future__ import annotations

import jasp
from jasp_bayes.bsts import (
    BstsBaseOptions,
    SeasonalitySpec,
    build_bsts_design_matrix,
    build_bsts_prediction_chart,
    build_component_states_chart,
    build_probability_control_chart,
    build_ribbon_line_chart,
    extract_state_arrays,
    fit_bsts_step,
    inclusion_bf_and_note,
    predict_bsts_step,
    prepare_bsts_series_step,
    resolve_burn,
    run_bayesian_state_space,
    time_axis_encoding,
)

BayesianStateSpaceOptions = BstsBaseOptions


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
