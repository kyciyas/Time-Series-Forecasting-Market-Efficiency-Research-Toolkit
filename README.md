# Time Series Forecasting & Market Efficiency Research Toolkit

## Overview

This project is a **quantitative research framework for financial time series analysis**, focusing on:

> **Modeling, forecasting, and statistical validation of interest rate dynamics**

The goal is to evaluate whether classical time series models (ARIMA family) can extract predictive structure from macro-financial data, and to test the limits of linear stochastic models under realistic market conditions.

---

## Key Features

### 1. Time Series Data Pipeline
- Integration with **Bank of Korea ECOS API**
- Automated data extraction and preprocessing
- Clean alignment of time index and numerical transformation
- Support for macro-financial indicators (e.g., Korean 3Y Treasury Yield)
- 
**Note:** This project does not include any API keys. Users must provide their own ECOS API key to run the data pipeline.
---

### 2. Econometric Modeling
Implemented models include:

- AR(1), AR(2)
- ARIMA(0,1,0) (Random Walk baseline)
- ARIMA(1,1,0)
- Rolling-window autoregression framework

Each model is evaluated under identical conditions for fair comparison.

---

### 3. Forecasting Framework
- Rolling-window out-of-sample forecasting
- Expanding and fixed window evaluation
- Multi-horizon prediction testing

Key objective:
> Assess whether historical structure improves predictive accuracy beyond naive benchmarks.

---

### 4. Model Evaluation Metrics

- RMSE (in-sample fit)
- RMSE (out-of-sample forecast)
- AIC / BIC model selection
- Residual diagnostics:
  - Mean / variance stability
  - Skewness
  - Kurtosis (fat-tail detection)

---

### 5. Statistical Diagnostics

- Augmented Dickey-Fuller (ADF) stationarity tests
- Autocorrelation Function (ACF)
- Partial Autocorrelation Function (PACF)
- Residual independence validation

These tests evaluate whether the underlying process is stationary or consistent with a random walk hypothesis.

---

## Key Findings

- The interest rate series exhibits **strong random walk characteristics**, with ARIMA models providing no meaningful improvement over baseline.
- Out-of-sample forecasting error increases significantly compared to in-sample fit, indicating **low predictability and weak linear structure**.
- Residual analysis shows **heavy-tailed distributions (high skewness and kurtosis)**, suggesting non-Gaussian behavior and the presence of extreme events.
- Statistical tests confirm that **first-difference transformation is required for stationarity**, consistent with macro-financial theory.

---

## Interpretation

This project demonstrates that:

- Classical linear time series models have **limited predictive power in macro interest rate data**
- Market dynamics are dominated by **noise and structural shocks rather than deterministic patterns**
- Simple benchmarks (Random Walk) remain highly competitive

---

## Project Structure

```plaintext
project/
├── data/                # Data ingestion (ECOS API)
├── models/              # AR, ARIMA implementations
├── evaluation/          # RMSE, AIC/BIC, diagnostics
├── analysis/            # ACF, PACF, ADF tests
├── main.py              # Experiment runner
└── README.md