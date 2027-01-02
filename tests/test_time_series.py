"""Comprehensive 4-layer verification suite for `jaspTimeSeriesNeo` (`jasp_time_series`).

Covers:
- Layer 0: Manifest, Description.qml, QML <-> Pydantic options contract (`check_qml_options=True`).
- Layer 1: Numerical parity against live R oracle (`tseries 0.10.59`, `forecast 9.0.0`,
           `stats::spec.pgram`, `bsts 0.9.11`) across all 5 analyses.
- Layer 2: Content-addressed `@jasp.step(cache="auto")` CAS hit tests across burn-in, CI, and plots.
- Layer 3: D11 `_end` encoded column tokens (spaces, Unicode, integer nominal factor, native `pl.Date`),
           QML `{value, types}` envelopes, `output_column`, `output_dataset`, and Vega-Lite v6 specs.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt

from jasp_time_series import (
    MODULE,
    arima_time_series,
    bayesian_state_space,
    descriptives_time_series,
    spectral_time_series,
    stationarity_time_series,
)
from jasp_time_series._common import compute_sample_acf, compute_sample_pacf
from jasp_time_series.arima import (
    _AUTO_ARIMA_MIN_ROOT,
    _arma_min_root,
    _is_valid_auto_arima_fit,
    auto_fit_sarimax,
    find_dominant_frequency,
    fit_sarimax,
)
from jasp_time_series.spectral import spec_pgram
from jasp_time_series.stationarity import adf_test, apply_boxcox, kpss_test, pp_test

_ORACLE_PATH = Path(__file__).parent / "fixtures" / "classic_time_series_oracle.json"


@pytest.fixture(scope="module")
def oracle() -> dict[str, Any]:
    return json.loads(_ORACLE_PATH.read_text(encoding="utf-8"))


# ── Layer 0: Module, Manifest, and QML Options Contract ──────────────────────


def test_layer0_module_and_qml_contract() -> None:
    warns = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected QML/module warnings: {warns}"
    assert set(MODULE.analyses.keys()) == {
        "DescriptivesTimeSeries",
        "StationarityTimeSeries",
        "ARIMATimeSeries",
        "SpectralTimeSeries",
        "bayesianStateSpace",
    }


# ── Layer 1A: DescriptivesTimeSeries Oracle Parity & Modes ───────────────────


def test_descriptives_oracle_parity_and_plots(oracle: dict[str, Any]) -> None:
    y = oracle["series"]["y_arma"]
    ref = oracle["descriptives"]

    res = jt.run(
        descriptives_time_series,
        {"y": y},
        {
            "dependent": "y",
            "descriptivesTableTransposed": False,
            "timeSeriesPlot": True,
            "timeSeriesPlotType": "both",
            "timeSeriesPlotDistribution": "density",
            "lagPlot": True,
            "lagPlotLag": 2,
            "lagPlotRegressionLine": True,
            "lagPlotRegressionType": "smooth",
            "lagPlotRegressionCi": True,
            "acf": True,
            "acfMaxLag": 10,
            "acfZeroLag": True,
            "acfCi": True,
            "acfCiType": "movingAverage",
            "pacf": True,
            "pacfMaxLag": 10,
        },
    )
    tbl = res.table("ts_descriptives")
    by_stat = {row["stat"]: row["val"] for row in tbl.rows}
    assert by_stat["Valid"] == ref["valid"]
    assert by_stat["Missing"] == ref["missing"]
    for label, key in (
        ("Mean", "mean"),
        ("Std. Deviation", "sd"),
        ("Variance", "var"),
        ("Range", "range"),
        ("Minimum", "min"),
        ("Maximum", "max"),
        ("Start", "start"),
        ("End", "end"),
        ("Lag 1 Autocorrelation", "ar1"),
    ):
        np.testing.assert_allclose(by_stat[label], ref[key], rtol=1e-11, atol=1e-12)

    # Exact ACF / PACF numerical parity against R stats::acf & stats::pacf
    _, acf_vals = compute_sample_acf(np.asarray(y), 10)
    _, pacf_vals = compute_sample_pacf(np.asarray(y), 10)
    np.testing.assert_allclose(acf_vals, ref["acf"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pacf_vals, ref["pacf"], rtol=1e-12, atol=1e-12)

    # Verify all plots emitted cleanly
    for pid in ("ts_plot", "ts_lag_plot", "ts_acf_plot", "ts_pacf_plot"):
        assert res.plot(pid).spec

    # Transposed table + histogram marginal + linear lag regression + row filter
    res_t = jt.run(
        descriptives_time_series,
        {"y": y},
        {
            "dependent": "y",
            "descriptivesTableTransposed": True,
            "filter": True,
            "filterBy": "row",
            "rowStart": 10,
            "rowEnd": 60,
            "timeSeriesPlot": True,
            "timeSeriesPlotDistribution": "histogram",
            "lagPlot": True,
            "lagPlotRegressionType": "linear",
        },
    )
    row0 = res_t.table("ts_descriptives").rows[0]
    assert row0["valid"] == 51
    assert res_t.plot("ts_plot").spec
    assert res_t.plot("ts_lag_plot").spec


# ── Layer 1B: StationarityTimeSeries Oracle Parity (tseries 0.10.59) ─────────


@pytest.mark.parametrize("series_key", ["arma", "rw", "rw_diff1"])
def test_stationarity_tests_exact_tseries_parity(oracle: dict[str, Any], series_key: str) -> None:
    if series_key == "arma":
        y = np.asarray(oracle["series"]["y_arma"], dtype=np.float64)
    elif series_key == "rw":
        y = np.asarray(oracle["series"]["y_rw"], dtype=np.float64)
    else:
        y = np.diff(np.asarray(oracle["series"]["y_rw"], dtype=np.float64))

    ref = oracle["stationarity"][series_key]

    r_adf = adf_test(y)
    assert r_adf["lag"] == ref["adf"]["lag"]
    np.testing.assert_allclose(r_adf["statistic"], ref["adf"]["stat"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_adf["p"], ref["adf"]["p"], rtol=1e-10, atol=1e-10)

    r_ppa = pp_test(y, test_type="Z(alpha)")
    assert r_ppa["lag"] == ref["pp_alpha"]["lag"]
    np.testing.assert_allclose(r_ppa["statistic"], ref["pp_alpha"]["stat"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_ppa["p"], ref["pp_alpha"]["p"], rtol=1e-10, atol=1e-10)

    r_ppt = pp_test(y, test_type="Z(t_alpha)")
    assert r_ppt["lag"] == ref["pp_t"]["lag"]
    np.testing.assert_allclose(r_ppt["statistic"], ref["pp_t"]["stat"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_ppt["p"], ref["pp_t"]["p"], rtol=1e-10, atol=1e-10)

    r_kl = kpss_test(y, null="Level")
    assert r_kl["lag"] == ref["kpss_level"]["lag"]
    np.testing.assert_allclose(r_kl["statistic"], ref["kpss_level"]["stat"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_kl["p"], ref["kpss_level"]["p"], rtol=1e-10, atol=1e-10)

    r_kt = kpss_test(y, null="Trend")
    assert r_kt["lag"] == ref["kpss_trend"]["lag"]
    np.testing.assert_allclose(r_kt["statistic"], ref["kpss_trend"]["stat"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_kt["p"], ref["kpss_trend"]["p"], rtol=1e-10, atol=1e-10)


def test_stationarity_transformations_analysis_and_output_column(oracle: dict[str, Any]) -> None:
    y_pos = np.asarray(oracle["series"]["y_pos"], dtype=np.float64)
    bc_vals, bc_lam = apply_boxcox(y_pos, "auto")
    np.testing.assert_allclose(bc_lam, oracle["stationarity"]["boxcox_lambda"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(bc_vals[:10], oracle["stationarity"]["boxcox_head"], rtol=1e-4, atol=1e-4)

    # Full analysis run: polynomial auto detrend + differencing + all 5 tests + ACF/PACF + save column
    y_rw = oracle["series"]["y_rw"]
    res = jt.run(
        stationarity_time_series,
        {"y": y_rw},
        {
            "dependent": "y",
            "adfTest": True,
            "ppTestRegressionCoefficient": True,
            "ppTestStudentized": True,
            "kpssLevel": True,
            "kpssTrend": True,
            "detrend": True,
            "polynomialSpecification": "auto",
            "polynomialSpecificationAutoMax": 4,
            "polynomialSpecificationAutoIc": "aic",
            "difference": False,
            "transformationSavedToData": True,
            "transformationColumn": "y_detrended",
            "timeSeriesPlot": True,
            "acf": True,
            "pacf": True,
        },
    )
    poly_tbl = res.table("stationarity_poly_table")
    for row, ref_row in zip(poly_tbl.rows, oracle["stationarity"]["poly_ics"]):
        assert row["degree"] == ref_row["degree"]
        np.testing.assert_allclose(row["aic"], ref_row["aic"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(row["bic"], ref_row["bic"], rtol=1e-10, atol=1e-10)

    st_tbl = res.table("stationarity_tests")
    assert len(st_tbl.rows) == 5
    saved_col = res.output_column("transformed")
    assert len(saved_col) == len(y_rw)
    assert res.plot("stationarity_ts_plot").spec
    assert res.plot("stationarity_acf_plot").spec
    assert res.plot("stationarity_pacf_plot").spec

    # Differencing test matches oracle rw_diff1 exactly!
    res_d = jt.run(
        stationarity_time_series,
        {"y": y_rw},
        {
            "dependent": "y",
            "adfTest": True,
            "kpssLevel": True,
            "difference": True,
            "differenceLag": 1,
            "differenceOrder": 1,
            "testNaAction": "listwise",
            "timeSeriesPlot": False,
        },
    )
    rows_d = res_d.table("stationarity_tests").rows
    np.testing.assert_allclose(rows_d[0]["statistic"], oracle["stationarity"]["rw_diff1"]["adf"]["stat"], rtol=1e-10)
    np.testing.assert_allclose(rows_d[1]["statistic"], oracle["stationarity"]["rw_diff1"]["kpss_level"]["stat"], rtol=1e-10)


# ── Layer 1C: ARIMATimeSeries Oracle Parity (forecast 9.0.0) ─────────────────


def test_arima_oracle_parity_arma11_arima111_sarima_arimax(oracle: dict[str, Any]) -> None:
    # 1. ARMA(1, 0, 1) with intercept
    y_arma = oracle["series"]["y_arma"]
    ref1 = oracle["arima"]["arma11"]
    res1 = jt.run(
        arima_time_series,
        {"y": y_arma},
        {
            "dependent": "y",
            "modelSpecification": "custom",
            "p": 1,
            "d": 0,
            "q": 1,
            "intercept": True,
            "timeSeriesPlot": True,
            "residualTimeSeries": True,
            "residualTimeSeriesDistribution": "density",
            "residualQQ": True,
            "residualAcf": True,
            "residualLjungBox": True,
            "residualMaxLag": 10,
            "residualSavedToData": True,
            "residualColumn": "arima_resid",
            "forecastLength": 6,
            "forecastTable": True,
            "forecastTimeSeries": True,
            "forecastSaveToDataset": True,
            "forecastSave": "ARMA11 Forecasts",
        },
    )
    ms1 = res1.table("arima_model_summary").rows[0]
    np.testing.assert_allclose(ms1["sigma"], ref1["sigma2"], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(ms1["ll"], ref1["loglik"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ms1["aic"], ref1["aic"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ms1["aicc"], ref1["aicc"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ms1["bic"], ref1["bic"], rtol=1e-4, atol=1e-3)

    c1 = {r["coefficients"]: r for r in res1.table("arima_coefficients").rows}
    # Oracle order: ar1, ma1, intercept
    np.testing.assert_allclose(c1["AR(1)"]["estimate"], ref1["coef"][0], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(c1["MA(1)"]["estimate"], ref1["coef"][1], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(c1["Intercept"]["estimate"], ref1["coef"][2], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(c1["AR(1)"]["SE"], ref1["se"][0], rtol=5e-2, atol=1e-2)
    np.testing.assert_allclose(c1["MA(1)"]["SE"], ref1["se"][1], rtol=5e-2, atol=1e-2)
    np.testing.assert_allclose(c1["Intercept"]["SE"], ref1["se"][2], rtol=5e-2, atol=1e-2)

    fc1 = res1.table("arima_forecasts").rows
    np.testing.assert_allclose([r["y"] for r in fc1], ref1["fc_mean"], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose([r["lower80"] for r in fc1], ref1["fc_lower80"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose([r["upper95"] for r in fc1], ref1["fc_upper95"], rtol=5e-3, atol=5e-3)

    # Check saved residual column & forecast output_dataset
    assert len(res1.output_column("residuals")) == len(y_arma)
    fc_ds = res1.output_dataset("forecasts")
    assert fc_ds.height == 6
    assert list(fc_ds.columns) == ["t", "y", "lower80", "upper80", "lower95", "upper95"]

    # Check all diagnostic & forecast plots exist
    for pid in (
        "arima_ts_plot",
        "arima_resid_ts_plot",
        "arima_resid_acf_plot",
        "arima_ljung_box_plot",
        "arima_resid_qq_plot",
        "arima_forecast_plot",
    ):
        assert res1.plot(pid).spec

    # 2. ARIMA(1, 1, 1) with drift
    y_rw = oracle["series"]["y_rw"]
    ref2 = oracle["arima"]["arima111_drift"]
    res2 = jt.run(
        arima_time_series,
        {"y": y_rw},
        {
            "dependent": "y",
            "modelSpecification": "custom",
            "p": 1,
            "d": 1,
            "q": 1,
            "intercept": True,
            "timeSeriesPlot": False,
            "forecastLength": 6,
            "forecastTable": True,
        },
    )
    ms2 = res2.table("arima_model_summary").rows[0]
    np.testing.assert_allclose(ms2["ll"], ref2["loglik"], rtol=2e-3, atol=2e-2)
    np.testing.assert_allclose(ms2["aicc"], ref2["aicc"], rtol=2e-3, atol=5e-2)
    fc2 = res2.table("arima_forecasts").rows
    np.testing.assert_allclose([r["y"] for r in fc2], ref2["fc_mean"], rtol=5e-3, atol=5e-2)

    # 3. Seasonal SARIMA(1, 0, 0)(0, 1, 1)[4] + dominant period detection
    y_seas = oracle["series"]["y_seas"]
    assert find_dominant_frequency(np.asarray(y_seas)) == oracle["arima"]["dominant_period_seas"]
    ref3 = oracle["arima"]["sarima"]
    res3 = jt.run(
        arima_time_series,
        {"y": y_seas},
        {
            "dependent": "y",
            "modelSpecification": "custom",
            "seasonal": True,
            "periodSpecification": "dominant",
            "p": 1,
            "d": 0,
            "q": 0,
            "P": 0,
            "D": 1,
            "Q": 1,
            "intercept": True,
            "timeSeriesPlot": False,
            "forecastLength": 8,
            "forecastTable": True,
        },
    )
    ms3 = res3.table("arima_model_summary").rows[0]
    np.testing.assert_allclose(ms3["ll"], ref3["loglik"], rtol=1e-2, atol=0.15)
    fc3 = res3.table("arima_forecasts").rows
    np.testing.assert_allclose([r["y"] for r in fc3], ref3["fc_mean"], rtol=2e-2, atol=0.15)

    # 4. ARIMAX(1, 0, 0) with exogenous covariate + future covariate forecasting via row filter
    y_ax = oracle["series"]["y_arimax"]
    x_cov = oracle["series"]["x_cov"]
    ref4 = oracle["arima"]["arimax"]
    res4 = jt.run(
        arima_time_series,
        {"y": y_ax, "x": x_cov},
        {
            "dependent": "y",
            "covariates": ["x"],
            "filter": True,
            "filterBy": "row",
            "rowStart": 1,
            "rowEnd": 90,
            "modelSpecification": "custom",
            "p": 1,
            "d": 0,
            "q": 0,
            "intercept": True,
            "timeSeriesPlot": False,
            "forecastLength": 6,
            "forecastTable": True,
        },
    )
    ms4 = res4.table("arima_model_summary").rows[0]
    np.testing.assert_allclose(ms4["ll"], ref4["loglik"], rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ms4["sigma"], ref4["sigma2"], rtol=1e-3, atol=1e-4)
    c4 = {r["coefficients"]: r for r in res4.table("arima_coefficients").rows}
    np.testing.assert_allclose(c4["AR(1)"]["estimate"], ref4["coef"][0], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(c4["Intercept"]["estimate"], ref4["coef"][1], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(c4["x"]["estimate"], ref4["coef"][2], rtol=2e-3, atol=2e-3)
    fc4 = res4.table("arima_forecasts").rows
    np.testing.assert_allclose([r["y"] for r in fc4], ref4["fc_mean"], rtol=2e-3, atol=5e-3)


def test_arima_auto_selection_and_missing_values(oracle: dict[str, Any]) -> None:
    y_arma = oracle["series"]["y_arma"]
    ref_auto = oracle["arima"]["auto_arma"]
    res_auto = jt.run(
        arima_time_series,
        {"y": y_arma},
        {
            "dependent": "y",
            "modelSpecification": "auto",
            "modelSpecificationAutoIc": "aicc",
            "intercept": True,
            "timeSeriesPlot": False,
        },
    )
    ms = res_auto.table("arima_model_summary").rows[0]
    # Auto ARIMA should achieve an AICc at least as good as (or very close to) R's stepwise auto.arima
    assert ms["aicc"] <= ref_auto["aicc"] + 1.5

    # Missing interior values handled via Rust augmented GHP Kalman filter
    y_miss = [None if i in (15, 42, 73) else v for i, v in enumerate(y_arma)]
    res_na = jt.run(
        arima_time_series,
        {"y": y_miss},
        {
            "dependent": "y",
            "modelSpecification": "custom",
            "p": 1,
            "d": 1,
            "q": 0,
            "intercept": True,
            "timeSeriesPlot": False,
            "forecastLength": 4,
            "forecastTable": True,
        },
    )
    assert math.isfinite(res_na.table("arima_model_summary").rows[0]["ll"])
    assert len(res_na.table("arima_forecasts").rows) == 4


def test_arima_missing_auto_diag_forecast_near_unit_root_guard() -> None:
    """Regression test for `arima_missing_auto_diag_forecast` near-unit-root & Hessian SE guards.

    Matches R `forecast::auto.arima` (`forecast:::myarima` + `forecast:::checkarima`): rejects
    near-unit-circle `ARIMA(2,0,3)` (`AR(2) = -0.9975`, `min_root = 1.00003 < 1.01`, NaN SEs)
    and selects `ARIMA(2,0,2)` with stable/invertible roots and finite SE/t/p/CI.
    """
    # Exact `y_missing_arma` series from `Tests/3way/time_series/datasets/ts_missing.arrow`
    y_missing_arma: list[float | None] = [
        31.5054, 30.7478, 28.7805, 26.5121, 27.6559, None, 31.5562, 32.0668, 30.4546, 30.0517,
        28.7263, 28.5059, 29.8043, 31.331, None, None, 27.9903, 28.1264, 29.3935, 31.3029,
        30.4671, 29.2087, 28.1115, 29.065, 30.9204, 30.0608, 28.2667, 27.7755, 28.9896, 28.5618,
        29.0563, 29.1924, 27.9577, 26.7591, 27.0266, 28.537, 30.1621, 29.71, 29.0209, 27.6001,
        28.3477, 30.0627, 31.4732, 31.054, 29.024, 27.4822, 27.153, 29.7814, 31.699, 31.1567,
        29.5613, 27.7861, 27.3983, 28.7974, 30.4396, 30.8642, 30.3489, 28.9567, None, 30.4077,
        30.8015, 29.8162, 30.0338, 27.9312, 28.5323, 28.6949, 30.6792, 30.2442, None, 28.8815,
        27.8372, 28.7396, 31.7645, 30.5739, 29.451, 28.7776,
    ]
    dates = [dt.date(2024, 6, 1) + dt.timedelta(days=i) for i in range(len(y_missing_arma))]
    y_arr = np.array([np.nan if v is None else v for v in y_missing_arma], dtype=np.float64)

    # Direct guard verification: ARIMA(2,0,3) hits near-unit-circle roots & is rejected
    fit_203 = fit_sarimax(y_arr, (2, 0, 3), include_constant=True, compute_hessian=True)
    assert fit_203["min_root"] < _AUTO_ARIMA_MIN_ROOT
    assert not _is_valid_auto_arima_fit(fit_203, "aicc")

    # Unit checks on `_arma_min_root` and `_is_valid_auto_arima_fit`
    empty = np.zeros(0, dtype=np.float64)
    assert _arma_min_root(np.array([0.9929, -0.9975]), empty, empty, empty, 1) < _AUTO_ARIMA_MIN_ROOT
    assert _arma_min_root(empty, np.array([-0.4470, 0.5587, 0.4773]), empty, empty, 1) < _AUTO_ARIMA_MIN_ROOT
    # Seasonal AR(1) with m=12: (1/0.92)^(1/12) ~= 1.00698 < 1.01 (matches R polyroot on expanded phi)
    assert _arma_min_root(empty, empty, np.array([0.92]), empty, 12) < _AUTO_ARIMA_MIN_ROOT
    # Trailing near-zero coefficients (<= 1e-8) are trimmed cleanly
    assert _arma_min_root(np.array([0.5, 1e-10]), empty, empty, empty, 1) == pytest.approx(2.0, rel=1e-9)
    # Valid roots but NaN SE / failed Hessian must still be rejected (`checkarima` parity)
    assert not _is_valid_auto_arima_fit(
        {"aicc": 100.0, "min_root": 1.5, "hessian_ok": True, "coef": [0.5], "se": [math.nan]},
        "aicc",
    )
    assert not _is_valid_auto_arima_fit(
        {"aicc": 100.0, "min_root": 1.5, "hessian_ok": False, "coef": [0.5], "se": [0.1]},
        "aicc",
    )

    # `auto_fit_sarimax` must select ARIMA(2,0,2) with well-conditioned roots & finite SEs
    auto_fit = auto_fit_sarimax(y_arr, seasonal=False, m=1, allow_constant=True, ic="aicc")
    assert auto_fit["order"] == (2, 0, 2)
    assert auto_fit["include_mean"] is True
    assert auto_fit["min_root"] >= _AUTO_ARIMA_MIN_ROOT
    assert auto_fit["hessian_ok"] is True
    assert all(math.isfinite(s) and s > 0.0 for s in auto_fit["se"])

    # Full `ARIMATimeSeries` scenario run matching `arima_missing_auto_diag_forecast`
    df = pl.DataFrame({"date": dates, "y_missing_arma": y_missing_arma})
    res = jt.run(
        arima_time_series,
        df,
        {
            "dependent": "y_missing_arma",
            "time": "date",
            "intercept": True,
            "seasonal": False,
            "modelSpecification": "auto",
            "modelSpecificationAutoIc": "aicc",
            "timeSeriesPlot": True,
            "timeSeriesPlotType": "line",
            "timeSeriesPlotDistribution": "none",
            "residualTimeSeries": True,
            "residualTimeSeriesType": "both",
            "residualTimeSeriesDistribution": "histogram",
            "residualQQ": True,
            "residualAcf": True,
            "residualAcfNaAction": "longest",
            "residualAcfCi": True,
            "residualAcfCiLevel": 0.95,
            "residualLjungBox": True,
            "residualLjungBoxNaAction": "longest",
            "ljungBoxSignificanceLevel": 0.05,
            "residualMaxLag": 10,
            "forecastLength": 5,
            "forecastTimeSeries": True,
            "forecastTimeSeriesType": "line",
            "forecastTimeSeriesObserved": True,
            "forecastTable": True,
        },
    )

    # Model Summary exact parity vs R `forecast::auto.arima` ARIMA(2,0,2)
    ms = res.table("arima_model_summary").rows[0]
    np.testing.assert_allclose(ms["sigma"], 0.6355278743, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ms["ll"], -84.2770830236, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ms["aic"], 180.5541660473, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ms["aicc"], 181.8666660473, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(ms["bic"], 194.1302453095, rtol=1e-4, atol=1e-3)

    # Coefficients table: ARIMA(2, 0, 2) with all finite SE/t/p/CI matching R
    coef_tbl = res.table("arima_coefficients")
    assert any("ARIMA(2, 0, 2)" in fn.text for fn in coef_tbl.footnotes)
    assert len(coef_tbl.rows) == 5
    r_ref_coefs = {
        "Intercept": (29.37458263, 0.10886312),
        "AR(1)": (0.95960964, 0.07748835),
        "AR(2)": (-0.88385551, 0.08166577),
        "MA(1)": (-0.31728473, 0.21842128),
        "MA(2)": (0.41154074, 0.17429006),
    }
    by_name = {row["coefficients"]: row for row in coef_tbl.rows}
    assert set(by_name.keys()) == set(r_ref_coefs.keys())
    for name, (est_ref, se_ref) in r_ref_coefs.items():
        row = by_name[name]
        for col in ("estimate", "SE", "t", "p", "lower", "upper"):
            assert math.isfinite(row[col]), f"{name}.{col} is not finite: {row[col]}"
        assert row["SE"] > 0.0
        assert row["lower"] < row["estimate"] < row["upper"]
        np.testing.assert_allclose(row["estimate"], est_ref, rtol=2e-3, atol=1e-3)
        np.testing.assert_allclose(row["SE"], se_ref, rtol=1e-2, atol=1e-3)

    # 5-step Kalman forecasts matching R `forecast::forecast`
    fc_rows = res.table("arima_forecasts").rows
    assert len(fc_rows) == 5
    r_ref_fc = [28.43682357, 29.32697759, 30.15774388, 30.16818769, 29.44393231]
    np.testing.assert_allclose([r["y"] for r in fc_rows], r_ref_fc, rtol=2e-3, atol=5e-3)


# ── Layer 1D: SpectralTimeSeries Exact Oracle Parity (stats::spec.pgram) ─────


def test_spectral_exact_spec_pgram_parity(oracle: dict[str, Any]) -> None:
    y_arma = np.asarray(oracle["series"]["y_arma"], dtype=np.float64)
    y_seas = np.asarray(oracle["series"]["y_seas"], dtype=np.float64)

    sp_raw = spec_pgram(y_arma, kernel_method=None, taper=0.0, demean=False, detrend=False)
    ref_raw = oracle["spectral"]["raw"]
    assert sp_raw["n_used"] == ref_raw["n_used"]
    np.testing.assert_allclose(sp_raw["bandwidth"], ref_raw["bandwidth"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp_raw["df"], ref_raw["df"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp_raw["freq"], ref_raw["freq"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp_raw["spec"], ref_raw["spec"], rtol=1e-11, atol=1e-11)

    sp_mod = spec_pgram(
        y_arma, kernel_method="modified.daniell", kernel_dims=[2, 3], taper=0.1, demean=True, detrend=True
    )
    ref_mod = oracle["spectral"]["modified_daniell"]
    np.testing.assert_allclose(sp_mod["bandwidth"], ref_mod["bandwidth"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp_mod["df"], ref_mod["df"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp_mod["spec"], ref_mod["spec"], rtol=1e-11, atol=1e-11)

    sp_dan = spec_pgram(
        y_seas, kernel_method="daniell", kernel_dims=[2], taper=0.05, demean=True, detrend=False
    )
    ref_dan = oracle["spectral"]["daniell"]
    np.testing.assert_allclose(sp_dan["bandwidth"], ref_dan["bandwidth"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp_dan["spec"], ref_dan["spec"], rtol=1e-11, atol=1e-11)

    # Full analysis run with noise overlays
    res = jt.run(
        spectral_time_series,
        {"y": y_arma.tolist()},
        {
            "dependent": "y",
            "kernel": True,
            "kernelMethod": "modified.daniell",
            "kernelTerm": [{"kernelDimension": 2}, {"kernelDimension": 3}],
            "taper": 0.1,
            "demean": True,
            "detrend": True,
            "whiteNoise": True,
            "pinkNoise": True,
            "brownNoise": True,
        },
    )
    np.testing.assert_allclose(
        res.table("spectral_density").rows[0]["bandwidth"], ref_mod["bandwidth"], rtol=1e-12
    )
    assert res.plot("spectral_psd_plot").spec


# ── Layer 1E: bayesianStateSpace Oracle Parity (`bsts 0.9.11`) & Full Features


def test_bsts_oracle_parity_all_models_and_plots(oracle: dict[str, Any]) -> None:
    y_rw = oracle["series"]["y_rw"]
    ref_ll = oracle["bsts"]["local_level"]

    # 1. Local Level + Prediction + All State/Control/Error Plots
    res_ll = jt.run(
        bayesian_state_space,
        {"y": y_rw},
        {
            "dependent": "y",
            "localLevelComponent": True,
            "mcmcDraws": 800,
            "seed": 42,
            "burninMethod": "auto",
            "burninAutomaticProportion": 0.1,
            "aggregatedStatesPlot": True,
            "aggregatedStatesPlotObservationsShown": True,
            "componentStatesPlot": True,
            "residualPlot": True,
            "forecastErrorPlot": True,
            "predictionHorizon": 6,
            "controlChartPlot": True,
            "controlChartPeriodEnd": 40,
            "controlChartSigmaThreshold": 2.0,
            "controlChartProbabilisticPlot": True,
        },
    )
    ms = res_ll.table("bsts_model_summary").rows[0]
    np.testing.assert_allclose(ms["resSd"], ref_ll["residual_sd"], rtol=0.2, atol=0.1)
    np.testing.assert_allclose(ms["predSd"], ref_ll["prediction_sd"], rtol=0.1, atol=0.05)
    np.testing.assert_allclose(ms["R2"], ref_ll["rsquare"], rtol=0.01, atol=0.01)
    np.testing.assert_allclose(ms["relGof"], ref_ll["relative_gof"], rtol=0.25, atol=0.15)
    for pid in (
        "bsts_aggregated_state_plot",
        "bsts_component_states_plot",
        "bsts_prediction_plot",
        "bsts_control_threshold_plot",
        "bsts_control_probability_plot",
        "bsts_residual_plot",
        "bsts_forecast_error_plot",
    ):
        assert res_ll.plot(pid).spec

    # 2. Local Linear Trend + Custom Seasonal(4) on y_seas
    y_seas = oracle["series"]["y_seas"]
    ref_ls = oracle["bsts"]["llt_seas4"]
    res_ls = jt.run(
        bayesian_state_space,
        {"y": y_seas},
        {
            "dependent": "y",
            "localLevelComponent": False,
            "localLinearTrendComponent": True,
            "seasonalities": [
                {
                    "name": "Quarterly",
                    "number": 4,
                    "duration": 1,
                    "inverseGammaPriorSd": "",
                    "inverseGammaPriorN": 0.01,
                    "normalPriorMean": 0.0,
                    "normalPriorSd": "",
                }
            ],
            "mcmcDraws": 800,
            "seed": 42,
            "predictionHorizon": 4,
            "componentStatesPlot": True,
        },
    )
    ms_ls = res_ls.table("bsts_model_summary").rows[0]
    np.testing.assert_allclose(ms_ls["predSd"], ref_ls["prediction_sd"], rtol=0.15, atol=0.15)
    np.testing.assert_allclose(ms_ls["R2"], ref_ls["rsquare"], rtol=0.02, atol=0.02)
    assert res_ls.plot("bsts_component_states_plot").spec
    assert res_ls.plot("bsts_prediction_plot").spec

    # 3. Local Level + Static Regression (strong + null predictor) + Conditional Table
    y_ax = oracle["series"]["y_arimax"]
    x_strong = oracle["series"]["x_cov"]
    x_noise = oracle["bsts"]["x_noise"]
    ref_reg = oracle["bsts"]["static_reg"]
    res_reg = jt.run(
        bayesian_state_space,
        {"y": y_ax, "x_strong": x_strong, "x_noise": x_noise},
        {
            "dependent": "y",
            "covariates": ["x_strong", "x_noise"],
            "modelTerms": [
                {"components": ["x_strong"], "isNuisance": False},
                {"components": ["x_noise"], "isNuisance": False},
            ],
            "localLevelComponent": True,
            "expectedPredictors": 1.0,
            "posteriorSummaryTable": True,
            "posteriorSummaryConditionalEstimates": True,
            "posteriorSummaryCiLevel": 0.95,
            "mcmcDraws": 900,
            "seed": 42,
        },
    )
    coef_map = {r["coef"]: r for r in res_reg.table("bsts_coefficients").rows}
    # Intercept is absorbed into local level -> blank numeric cells
    assert coef_map["(Intercept)"]["mean"] is None
    assert coef_map["(Intercept)"]["BFinc"] is None
    # Strong predictor included with ~1.0 probability and mean matching R bsts 0.9.11
    assert coef_map["x_strong"]["postIncP"] > 0.95
    np.testing.assert_allclose(coef_map["x_strong"]["mean"], ref_reg["mean"][1], rtol=0.08, atol=0.15)
    # Noise predictor low inclusion probability
    assert coef_map["x_noise"]["postIncP"] < 0.25
    # Conditional table present
    cond_tbl = res_reg.table("bsts_coefficients_conditional")
    assert len(cond_tbl.rows) == 3


def test_bsts_all_remaining_components_nuisance_and_missing_y(oracle: dict[str, Any]) -> None:
    y = oracle["series"]["y_arimax"][:60]
    x = oracle["series"]["x_cov"][:60]
    # Non-alphabetical Enum factor levels ("High" before "Low")
    grp_series = pl.Series("grp", ["High" if i % 2 == 0 else "Low" for i in range(60)]).cast(
        pl.Enum(["High", "Low"])
    )
    df = pl.DataFrame({"y": y, "x": x, "grp": grp_series})

    # Semi-local linear trend + Auto-AR + Dynamic Regression + isNuisance + Fixed Factor
    res = jt.run(
        bayesian_state_space,
        df,
        {
            "dependent": "y",
            "covariates": ["x"],
            "fixedFactors": ["grp"],
            "modelTerms": [
                {"components": ["x"], "isNuisance": True},
                {"components": ["grp"], "isNuisance": False},
            ],
            "localLevelComponent": False,
            "semiLocalLinearTrendComponent": True,
            "autoregressiveComponent": True,
            "autoregressiveLagSelectionMethod": "auto",
            "autoregressiveMaxLags": 2,
            "dynamicRegressionComponent": True,
            "posteriorSummaryTable": True,
            "mcmcDraws": 250,
            "seed": 7,
            "burninMethod": "manual",
            "burninManualDraws": 50,
        },
    )
    coef_map = {r["coef"]: r for r in res.table("bsts_coefficients").rows}
    # Reference level is "High" (Enum order preserved!), so dummy column is "grp (Low)"
    assert "grp (Low)" in coef_map
    assert "grp (High)" not in coef_map
    # Nuisance term x has priorIncP == 1.0 and BFinc == None
    assert coef_map["x"]["priorIncP"] == 1.0
    assert coef_map["x"]["postIncP"] == 1.0
    assert coef_map["x"]["BFinc"] is None

    # No-level model (manual AR only) + missing y values -> Harvey GOF is None + intercept forced into null model
    y_na = [None if i in (5, 20) else v for i, v in enumerate(y)]
    res_nolv = jt.run(
        bayesian_state_space,
        {"y": y_na, "x": x},
        {
            "dependent": "y",
            "covariates": ["x"],
            "localLevelComponent": False,
            "autoregressiveComponent": True,
            "autoregressiveLagSelectionMethod": "manual",
            "autoregressiveLags": 1,
            "posteriorSummaryTable": True,
            "mcmcDraws": 200,
            "seed": 9,
        },
    )
    assert res_nolv.table("bsts_model_summary").rows[0]["relGof"] is None
    cmap_nolv = {r["coef"]: r for r in res_nolv.table("bsts_coefficients").rows}
    assert cmap_nolv["(Intercept)"]["priorIncP"] == 1.0
    assert cmap_nolv["(Intercept)"]["mean"] is not None


# ── Layer 2: Content-Addressed Step Caching (CAS Hits) ───────────────────────


def test_layer2_cas_hits_bsts_arima_spectral(tmp_path: Path, oracle: dict[str, Any]) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    ds_path = tmp_path / "ts_cas.json"
    ds = jt.make_dataset({"y": oracle["series"]["y_rw"][:60]}, ds_path, dataset_id="cas-ts")

    # 1. BSTS: toggling burn-in, CI level, and plots MUST hit CAS on fit_bsts_step!
    r1 = jt.run(
        bayesian_state_space,
        ds,
        {
            "dependent": "y",
            "localLevelComponent": True,
            "mcmcDraws": 200,
            "seed": 11,
            "burninMethod": "manual",
            "burninManualDraws": 20,
            "aggregatedStatesPlot": False,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r1.stats.misses_persisted >= 1

    r2 = jt.run(
        bayesian_state_space,
        ds,
        {
            "dependent": "y",
            "localLevelComponent": True,
            "mcmcDraws": 200,
            "seed": 11,
            "burninMethod": "manual",
            "burninManualDraws": 50,
            "aggregatedStatesPlot": True,
            "aggregatedStateAndErrorPlotsCiLevel": 0.90,
            "residualPlot": True,
            "controlChartPlot": True,
            "controlChartPeriodEnd": 30,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r2.stats.hits >= 2  # prepare_time_series_step + fit_bsts_step both hit!
    assert r2.stats.misses_persisted == 0

    # 2. ARIMA: toggling forecast table/plot and residual QQ hits fit_arima_step
    a1 = jt.run(
        arima_time_series,
        ds,
        {
            "dependent": "y",
            "modelSpecification": "custom",
            "p": 1,
            "d": 1,
            "q": 0,
            "timeSeriesPlot": False,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert a1.stats.misses_persisted >= 1
    a2 = jt.run(
        arima_time_series,
        ds,
        {
            "dependent": "y",
            "modelSpecification": "custom",
            "p": 1,
            "d": 1,
            "q": 0,
            "timeSeriesPlot": False,
            "residualQQ": True,
            "forecastLength": 5,
            "forecastTable": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert a2.stats.hits >= 2  # prepare + fit_arima_step hit!

    # 3. Spectral: toggling noise overlays hits compute_spectral_step
    s1 = jt.run(
        spectral_time_series,
        ds,
        {"dependent": "y", "whiteNoise": False},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert s1.stats.misses_persisted >= 1
    s2 = jt.run(
        spectral_time_series,
        ds,
        {"dependent": "y", "whiteNoise": True, "pinkNoise": True},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert s2.stats.hits >= 2  # prepare + compute_spectral_step hit!


# ── Layer 3: D11 `_end` Encoded Tokens + Integer Factor + Native Date + QML ──


def test_layer3_d11_encoded_all_five_analyses(oracle: dict[str, Any]) -> None:
    n = 60
    start_date = dt.date(2024, 1, 1)
    dates = [start_date + dt.timedelta(days=i) for i in range(n)]
    # Deliberately unsorted dates to exercise stable Time sorting!
    perm = list(range(n))
    perm[0], perm[1] = perm[1], perm[0]
    y_vals = [oracle["series"]["y_arimax"][i] for i in perm]
    x_vals = [oracle["series"]["x_cov"][i] for i in perm]
    grp_int = [i % 2 for i in perm]  # integer 0/1 nominal factor like contBinom!
    dates_p = [dates[i] for i in perm]

    df = pl.DataFrame(
        {
            "Price (€/kg)": y_vals,
            "Covariate (A+B)": x_vals,
            "Group 0/1": pl.Series("Group 0/1", [str(g) for g in grp_int]).cast(pl.Enum(["0", "1"])),
            "측정 날짜": dates_p,
        }
    )

    # 1. DescriptivesTimeSeries (encoded + QML {value, types} envelope)
    r_desc = jt.run(
        descriptives_time_series,
        df,
        {
            "dependent": {"value": "Price (€/kg)", "types": ["scale"]},
            "time": {"value": "측정 날짜", "types": ["scale"]},
            "timeSeriesPlot": True,
            "lagPlot": True,
            "acf": True,
            "pacf": True,
        },
        encoded=True,
    )
    jt.assert_no_leaked_tokens(r_desc.document, check_ids=True)

    # 2. StationarityTimeSeries (encoded + date filter)
    r_stat = jt.run(
        stationarity_time_series,
        df,
        {
            "dependent": "Price (€/kg)",
            "time": "측정 날짜",
            "filter": True,
            "filterBy": "date",
            "dateStart": "2024-01-05",
            "dateEnd": "2024-02-20",
            "adfTest": True,
            "ppTestStudentized": True,
            "kpssLevel": True,
            "timeSeriesPlot": True,
            "acf": True,
        },
        encoded=True,
    )
    jt.assert_no_leaked_tokens(r_stat.document, check_ids=True)

    # 3. ARIMATimeSeries (encoded + covariates + forecast output_dataset)
    r_ar = jt.run(
        arima_time_series,
        df,
        {
            "dependent": "Price (€/kg)",
            "time": "측정 날짜",
            "covariates": ["Covariate (A+B)"],
            "filter": True,
            "filterBy": "row",
            "rowStart": 1,
            "rowEnd": 50,
            "modelSpecification": "custom",
            "p": 1,
            "d": 0,
            "q": 0,
            "residualTimeSeries": True,
            "residualQQ": True,
            "residualLjungBox": True,
            "forecastLength": 4,
            "forecastTable": True,
            "forecastTimeSeries": True,
            "forecastSaveToDataset": True,
        },
        encoded=True,
    )
    jt.assert_no_leaked_tokens(r_ar.document, check_ids=True)

    # 4. SpectralTimeSeries (encoded)
    r_sp = jt.run(
        spectral_time_series,
        df,
        {
            "dependent": "Price (€/kg)",
            "time": "측정 날짜",
            "kernel": True,
            "kernelMethod": "modified.daniell",
            "kernelTerm": [{"kernelDimension": 2}],
            "taper": 0.1,
            "whiteNoise": True,
        },
        encoded=True,
    )
    jt.assert_no_leaked_tokens(r_sp.document, check_ids=True)

    # 5. bayesianStateSpace (encoded + covariate + integer 0/1 factor + all plots)
    r_bs = jt.run(
        bayesian_state_space,
        df,
        {
            "dependent": "Price (€/kg)",
            "time": "측정 날짜",
            "covariates": ["Covariate (A+B)"],
            "fixedFactors": ["Group 0/1"],
            "modelTerms": [
                {"components": ["Covariate (A+B)"], "isNuisance": False},
                {"components": ["Group 0/1"], "isNuisance": False},
            ],
            "localLevelComponent": True,
            "posteriorSummaryTable": True,
            "posteriorSummaryConditionalEstimates": True,
            "aggregatedStatesPlot": True,
            "aggregatedStatesPlotObservationsShown": True,
            "componentStatesPlot": True,
            "residualPlot": True,
            "forecastErrorPlot": True,
            "controlChartPlot": True,
            "controlChartPeriodEnd": 25,
            "controlChartProbabilisticPlot": True,
            "mcmcDraws": 200,
            "seed": 42,
        },
        encoded=True,
    )
    jt.assert_no_leaked_tokens(r_bs.document, check_ids=True)
    coef_names = {r["coef"] for r in r_bs.table("bsts_coefficients").rows}
    assert "Covariate (A+B)" in coef_names
    assert "Group 0/1 (1)" in coef_names


# ── Edge Cases, Guardrails, Ambiguous Time & Ljung-Box Oracle Parity ─────────


def test_edge_cases_guardrails_and_ljung_box_parity(oracle: dict[str, Any]) -> None:
    from jasp_time_series.arima import compute_ljung_box_step

    # 1. Exact Ljung-Box p-value parity against R stats::Box.test on arma11 residuals
    y_arma = oracle["series"]["y_arma"]
    fit1 = fit_sarimax(np.asarray(y_arma), (1, 0, 1), include_constant=True)
    lb = compute_ljung_box_step(fit1["residuals"], 10, 2, "listwise", 0.05)
    assert lb["lags"] == oracle["arima"]["arma11"]["ljung_box_lags"]
    np.testing.assert_allclose(lb["p_values"], oracle["arima"]["arma11"]["ljung_box_p"], rtol=2e-3, atol=2e-3)

    # 2. Empty dependent preview tables across all 5 analyses
    for fn in (
        descriptives_time_series,
        stationarity_time_series,
        arima_time_series,
        spectral_time_series,
        bayesian_state_space,
    ):
        r_empty = jt.run(fn, {"y": [1.0, 2.0, 3.0]}, {"dependent": ""})
        assert r_empty.document.status == "complete"

    # 3. Ambiguous date Time variable triggers warning & falls back to row order
    r_amb = jt.run(
        descriptives_time_series,
        {"y": [1.0, 2.0, 3.0, 4.0, 5.0], "t": ["01-02-2020", "02-03-2020", "03-04-2020", "04-05-2020", "05-06-2020"]},
        {"dependent": "y", "time": "t", "timeSeriesPlot": False},
    )
    assert "time_warning" in r_amb.node_ids

    # 4. Stationarity negative-value log guardrail
    r_neg = jt.run(
        stationarity_time_series,
        {"y": [-2.0, 1.0, 3.0, 4.0, 5.0]},
        {"dependent": "y", "log": True, "timeSeriesPlot": False},
    )
    assert "stationarity_transform_error" in r_neg.node_ids

    # 5. ARIMA m=1 with seasonal order > 0 guardrail
    r_m1 = jt.run(
        arima_time_series,
        {"y": y_arma[:40]},
        {
            "dependent": "y",
            "modelSpecification": "custom",
            "seasonal": True,
            "periodSpecification": "custom",
            "m": 1,
            "P": 1,
            "timeSeriesPlot": False,
        },
    )
    assert "arima_fit_error" in r_m1.node_ids

    # 6. BSTS invalid controlChartPeriodEnd + missing covariate guardrails
    r_ctrl_err = jt.run(
        bayesian_state_space,
        {"y": y_arma[:30]},
        {
            "dependent": "y",
            "localLevelComponent": True,
            "controlChartPlot": True,
            "controlChartPeriodEnd": 100,
            "mcmcDraws": 50,
            "seed": 1,
        },
    )
    assert "bsts_control_err" in r_ctrl_err.node_ids

    r_cov_na = jt.run(
        bayesian_state_space,
        {"y": y_arma[:20], "x": [None if i == 3 else float(i) for i in range(20)]},
        {
            "dependent": "y",
            "covariates": ["x"],
            "localLevelComponent": True,
            "mcmcDraws": 50,
        },
    )
    assert "bsts_cov_err" in r_cov_na.node_ids


def test_bsts_ci_ribbons_and_residual_sign_parity(oracle: dict[str, Any]) -> None:
    """Verify BSTS ribbon plots in `jasp-time-series` omit `order` on `mark_area` (rendering
    visible CI ribbons) and match CRAN `bsts::residuals.bsts` (`agg_state - y`) sign."""
    y_seas = oracle["series"]["y_seas"]
    n = len(y_seas)
    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(n)]

    res = jt.run(
        bayesian_state_space,
        {"date": dates, "y": y_seas},
        {
            "dependent": "y",
            "time": "date",
            "localLevelComponent": False,
            "localLinearTrendComponent": True,
            "seasonalities": [
                {
                    "name": "Quarterly",
                    "number": 4,
                    "duration": 1,
                    "inverseGammaPriorSd": 0.05,
                    "inverseGammaPriorN": 0.5,
                    "normalPriorMean": 0.0,
                    "normalPriorSd": 1.0,
                }
            ],
            "aggregatedStateAndErrorPlotsCiLevel": 0.90,
            "aggregatedStatesPlot": True,
            "aggregatedStatesPlotObservationsShown": True,
            "componentStatesPlot": True,
            "controlChartPlot": True,
            "controlChartPeriodEnd": 30,
            "residualPlot": True,
            "forecastErrorPlot": True,
            "mcmcDraws": 150,
            "burninMethod": "auto",
            "burninAutomaticProportion": 0.1,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res.document)

    for pid, expected_marks in (
        ("bsts_aggregated_state_plot", ["area", "line", "circle"]),
        ("bsts_control_threshold_plot", ["area", "rule", "line"]),
        ("bsts_residual_plot", ["area", "line"]),
        ("bsts_forecast_error_plot", ["area", "line"]),
    ):
        spec = res.plot(pid).spec
        layers = spec["layer"]
        assert [l["mark"]["type"] for l in layers] == expected_marks
        area = layers[0]
        assert area["mark"]["clip"] is True
        assert area["mark"]["opacity"] > 0.0
        assert "order" not in area["encoding"], f"{pid} area layer must omit `order`"
        assert area["encoding"]["y"]["field"] == "lo"
        assert area["encoding"]["y2"]["field"] == "hi"
        data_ref = area.get("data") or spec["data"]
        rows = spec["datasets"][data_ref["name"]]
        assert any(r["hi"] > r["lo"] for r in rows if r["lo"] is not None and r["hi"] is not None)

    # Residual sign matches CRAN `bsts::residuals.bsts` (`agg_state - y`)
    agg_spec = res.plot("bsts_aggregated_state_plot").spec
    agg_means = np.array(
        [r["mean"] for r in agg_spec["datasets"][agg_spec["layer"][1]["data"]["name"]]],
        dtype=np.float64,
    )
    res_spec = res.plot("bsts_residual_plot").spec
    res_means = np.array(
        [r["mean"] for r in res_spec["datasets"][res_spec["data"]["name"]]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(res_means, agg_means - np.asarray(y_seas, dtype=np.float64), rtol=1e-10, atol=1e-10)


