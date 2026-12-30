"""NEO JASP Python Time Series module (`jaspTimeSeriesNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .arima import ARIMATimeSeriesOptions, arima_time_series
from .bayesian_state_space import (
    BayesianStateSpaceOptions,
    SeasonalitySpec,
    bayesian_state_space,
)
from .descriptives import DescriptivesTimeSeriesOptions, descriptives_time_series
from .spectral import SpectralTimeSeriesOptions, spectral_time_series
from .stationarity import StationarityTimeSeriesOptions, stationarity_time_series

_UI_DIR = Path(str(files("jasp_time_series") / "jaspTimeSeriesNeo"))

MODULE = jasp.JaspModule(
    name="jaspTimeSeriesNeo",
    version="0.1.0",
    analyses={
        "DescriptivesTimeSeries": descriptives_time_series,
        "StationarityTimeSeries": stationarity_time_series,
        "ARIMATimeSeries": arima_time_series,
        "SpectralTimeSeries": spectral_time_series,
        "bayesianStateSpace": bayesian_state_space,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "ARIMATimeSeriesOptions",
    "BayesianStateSpaceOptions",
    "DescriptivesTimeSeriesOptions",
    "SeasonalitySpec",
    "SpectralTimeSeriesOptions",
    "StationarityTimeSeriesOptions",
    "arima_time_series",
    "bayesian_state_space",
    "descriptives_time_series",
    "spectral_time_series",
    "stationarity_time_series",
]
