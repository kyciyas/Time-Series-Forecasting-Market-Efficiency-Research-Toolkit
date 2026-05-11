# Time Series Forecasting & Market Efficiency Research Toolkit
> **Language**: [English] | [한국어](./README_KR.md)
## Overview

This project is a **quantitative research framework for financial time series analysis**, focusing on:

> **Modeling, forecasting, and statistical validation of interest rate dynamics**

The goal is to evaluate whether classical time series models (AR / ARIMA family) can extract predictive structure from macro-financial data, and to test the limits of linear stochastic models under realistic market conditions.

---

## Key Features

### 1. Data Pipeline
- Integration with **Bank of Korea ECOS API**
- Automated data extraction and preprocessing
- Clean alignment of time index and numerical transformation
- Support for macro-financial indicators (e.g., Korean 3Y Treasury Yield)

 **Note:** This project does not include any API keys. Users must provide their own ECOS API key to run the data pipeline.

---

### 2. Econometric Modeling

Implemented models include:

- AR(1), AR(2) models (`AR.py`)
- ARIMA(0,1,0) (Random Walk baseline)
- ARIMA(1,1,0) and extended ARIMA variants (`ARIMA.py`)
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

## Project Structure

```plaintext
project/
├── main.py
├── Datahandler.py
├── AR.py
├── ARIMA.py
├── evaluation/          # (optional extensions: metrics / utils)
├── analysis/           # (ACF, PACF, ADF helpers if separated)
└── README.md
```
## Module Description

### Datahandler.py
- Downloads and preprocesses macro-financial time series data  
- Handles time alignment, missing values, and transformation  
- Outputs clean price/return series for modeling  

### AR.py
- Implements AR(p) rolling-window forecasting  
- Supports multi-lag experimentation  
- Produces prediction series and evaluation metrics  

### ARIMA.py
- Implements ARIMA family models  
- Includes AIC/BIC model selection  
- Provides in-sample and out-of-sample evaluation  
- Residual diagnostics and statistical testing  

### main.py
- Orchestrates full pipeline  
- Runs data → model → evaluation workflow  
- Produces comparative results across models  

---

## Tech Stack

- Python  
- NumPy / Pandas  
- Statsmodels  
- Scikit-learn  
- Matplotlib  
- ECOS API (Bank of Korea)  

---

## Skills Demonstrated

- Time series econometrics  
- Statistical hypothesis testing  
- Forecast evaluation design  
- Model comparison and validation  
- Modular research code architecture  
- Financial data preprocessing  

---

## Future Work

- Extension to GARCH volatility modeling  
- Regime-switching models (Markov models)  
- Machine learning-based forecasting benchmarks  
- Integration with portfolio construction / alpha pipeline  

---

## Summary

This project provides an empirical investigation of classical econometric models applied to macro-financial time series, highlighting the limitations of linear forecasting approaches in the presence of non-stationarity and fat-tailed distributions.