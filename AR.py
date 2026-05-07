import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg
from sklearn.metrics import mean_squared_error
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.tsaplots import plot_pacf
from statsmodels.tsa.stattools import adfuller

class AutoregressionEngine:
    def __init__(self, rates, dates):
        self.rates = rates
        self.dates = dates
        self.lags = 1
        self.windows = 252
        self.test_lags = 30

        self.models = {}
        self.regression = {}
    def add_model(self, name, lags = 1, windows = 252):
        self.models[name] = {'lags': lags, "windows": windows}

    def run(self):
        if len(self.models) == 0:
            raise Exception('Add at least one model')

        for name, res in self.models.items():
            if len(self.rates) < res['windows']:
                continue

        for name, res in self.models.items():
            predictions = []
            for i in range(res['windows'], len(self.rates)):
                train = self.rates[i - res['windows']:i]
                model = AutoReg(train, lags=res['lags'])
                model_fit = model.fit()
                pred = model_fit.predict(start=len(train), end=len(train))
                predictions.append(pred[0])
            self.regression[name] = {'results': predictions}

    def plot(self, figsize=(12, 6)):

        if len(self.regression) == 0:
            raise Exception("Run models first")

        plt.figure(figsize=figsize)

        actual = np.array(self.rates)
        dates = self.dates

        for name, res in self.regression.items():
            preds = np.array(res['results'])

            # align (rolling prediction starts after window)
            window = self.models[name]['windows']
            pred_dates = dates[window:]

            actual_aligned = actual[window:]

            plt.plot(pred_dates, actual_aligned, label="Actual", linewidth=2, alpha=0.6)
            plt.plot(pred_dates, preds, label=f"{name} Prediction", alpha=0.8)

        plt.title("Rolling Autoregression Forecast")
        plt.legend()
        plt.show()

    def compute_rmse_from_regression(self, debug=False):
        rmse_results = {}
        actual = np.array(self.rates)
        for name, res in self.regression.items():
            preds = np.array(res['results'])

            window = self.models[name]['windows']

            actual_aligned = actual[window:]

            # safety check
            min_len = min(len(actual_aligned), len(preds))
            rmse = np.sqrt(mean_squared_error(actual_aligned[:min_len], preds[:min_len]))
            rmse_results[name] = rmse

        if debug:
            for name, rmse in rmse_results.items():
                print(f"{name} RMSE: {rmse:.6f}")

        return rmse_results

    def plot_residuals(self, figsize=(12, 6)):

        if len(self.regression) == 0:
            raise Exception("Run models first")
        actual = np.array(self.rates)
        plt.figure(figsize=figsize)
        styles = ['-', '--', '-.', ':']
        colors = plt.cm.Dark2.colors  # 대비 강한 palette
        for idx, (name, res) in enumerate(self.regression.items()):
            preds = np.array(res['results'])
            window = self.models[name]['windows']
            actual_aligned = actual[window:]
            min_len = min(len(preds), len(actual_aligned))
            residuals = actual_aligned[:min_len] - preds[:min_len]
            plt.plot(
                residuals,
                label=name,
                color=colors[idx % len(colors)],
                linestyle=styles[idx % len(styles)],
                linewidth=1.5,
                alpha=0.85
            )
        plt.axhline(0, color='black', linestyle='--', linewidth=1)
        plt.title("Residuals of AR Models")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_acf_diagnostics(self, model_name):

        if model_name not in self.regression:
            raise Exception(f"{model_name} not run yet")

        rates = np.array(self.rates)

        preds = np.array(self.regression[model_name]['results'])
        window = self.models[model_name]['windows']

        actual_aligned = rates[window:]
        min_len = min(len(preds), len(actual_aligned))

        residuals = actual_aligned[:min_len] - preds[:min_len]

        # 1. ACF of raw series
        # plt.figure(figsize=(10,4))
        plot_acf(rates, lags=self.test_lags)
        plt.title(f"ACF of Original Series ({model_name})")
        plt.show()

        # 2. ACF of residuals
        # plt.figure(figsize=(10,4))
        plot_acf(residuals, lags=self.test_lags)
        plt.title(f"ACF of Residuals ({model_name})")
        plt.show()

    def run_adf_test(self, debug=False):

        rates = np.array(self.rates)

        results = {}

        # 1. Raw series ADF
        result = adfuller(rates)

        results["raw"] = {"adf_stat": result[0], "p_value": result[1], "critical_values": result[4]}

        if debug:
            print("\n[ADF - Raw Series]")
            print("ADF Statistic:", round(result[0], 5))
            print("p-value:", round(result[1], 5))
            for k, v in result[4].items():
                print(f"Critical Value {k}: {round(v, 5)}")

        # 2. Differenced series ADF
        diff_rates = np.diff(rates)

        result_diff = adfuller(diff_rates)

        results["diff"] = {"adf_stat": result_diff[0], "p_value": result_diff[1], "critical_values": result_diff[4]}

        if debug:
            print("\n[ADF - Differenced Series]")
            print("ADF Statistic:", round(result_diff[0], 5))
            print("p-value:", round(result_diff[1], 5))
            for k, v in result_diff[4].items():
                print(f"Critical Value {k}: {round(v, 5)}")

        # 3. ACF / PACF (diff)
        # plt.figure(figsize=(10, 4))
        plot_acf(diff_rates, lags=self.test_lags)
        plt.title("ACF of Differenced Rates")
        plt.show()

        # plt.figure(figsize=(10, 4))
        plot_pacf(diff_rates, lags=self.test_lags)
        plt.title("PACF of Differenced Rates")
        plt.show()

        return results

        return results