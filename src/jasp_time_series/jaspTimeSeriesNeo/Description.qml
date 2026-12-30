import QtQuick
import JASP.Module

Description
{
	name		: "jaspTimeSeriesNeo"
	title		: qsTr("Time Series (NEO)")
	description	: qsTr("This module offers classical and Bayesian time series analyses.")
	version			: "0.1.0"
	author		: "Sophie Berkhout, Fridtjof Petersen, Henrik Godmann"
	maintainer	: "JASP Team"
	website		: "https://jasp-stats.org"
	license		: "GPL (>= 2)"
	icon		: "analysis-time-series.svg"
	preloadData: true
	hasWrappers: true

	GroupTitle
	{
		title:		qsTr("Descriptives")
		icon:		"analysis-time-series.svg"
	}

	Analysis
	{
		title:		qsTr("Time Series Descriptives")
		func:		"DescriptivesTimeSeries"
	}

	GroupTitle
	{
		title:		qsTr("Classical")
		icon:		"analysis-time-series.svg"
	}

	Analysis
	{
		title:		qsTr("Stationarity")
		func:		"StationarityTimeSeries"
	}

	Analysis
	{
		title:  qsTr("ARIMA")
		func:		"ARIMATimeSeries"
	}

	Analysis
	{
		title:	qsTr("Spectral Analysis")
		func:		"SpectralTimeSeries"
	}

	GroupTitle
	{
		title:		qsTr("Bayesian")
		icon:		"bsts.svg"
	}

	Analysis
	{
		menu:		qsTr("Gaussian State Space Models")
		title:		qsTr("Bayesian Gaussian State Space Models")
		func:		"bayesianStateSpace"
		qml:		"bayesianStateSpace.qml"
		preloadData:	false
	}

}
