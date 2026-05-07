import requests
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
import numpy as np
from sklearn.metrics import mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.tsaplots import plot_pacf
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt

import Datahandler
import AR
import ARIMA

API_KEY = ""

url = f"""
https://ecos.bok.or.kr/api/StatisticSearch/
{API_KEY}/json/kr/1/5000/
817Y002/D/20100101/20250101/010210000
"""
url = url.replace("\n", "")

data = Datahandler.Datahandler(url)
rates = data.get_rates()
dates = data.get_dates()

ar = AR.AutoregressionEngine(rates, dates)

ar.add_model("AR1", lags=1, windows=252)
ar.add_model("AR2", lags=2, windows=252)
ar.add_model("AR3", lags=3, windows=252)

ar.run()
ar.plot()

rmse_results = ar.compute_rmse_from_regression()

ar.plot_residuals()
ar.plot_acf_diagnostics("AR1")
ar.plot_acf_diagnostics("AR2")
ar.plot_acf_diagnostics("AR3")

adf_results = ar.run_adf_test(debug=True)

ARIMA = ARIMA.ARIMAEngine(rates)

ARIMA.add_model("ARIMA_1_1_0", (1,1,0))
ARIMA.add_model("ARIMA_0_1_0 (RW)", (0,1,0))
#ARIMA.add_model("ARIMA_1_1_1", (1,1,1))
#ARIMA.add_model("ARIMA_3_1_0", (3,1,0))

results = ARIMA.fit()

ARIMA.summary()

best_aic_name, best_aic_model = ARIMA.best_model("aic")
best_bic_name, best_bic_model = ARIMA.best_model("bic")

print("Best AIC model:", best_aic_name)
print("Best BIC model:", best_bic_name)

report = ARIMA.run_tests(best_aic_name)

print(report)