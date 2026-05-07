import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
from scipy.stats import skew, kurtosis

class ARIMAEngine:
    def __init__(self, series):
        self.series = np.array(series)
        # (name -> order)
        self.models = {}
        # results storage
        self.results = {}

    # Add model
    def add_model(self, name, order=(1,1,0)):
        self.models[name] = order

    # Fit all models
    def fit(self):

        if len(self.models) == 0:
            raise Exception("No models added")

        for name, order in self.models.items():

            model = ARIMA(self.series, order=order)
            fitted = model.fit()

            self.results[name] = {
                "order": order,
                "model": fitted,
                "aic": fitted.aic,
                "bic": fitted.bic,
                "fitted_values": fitted.fittedvalues
            }

        return self.results

    # Print comparison
    def summary(self):

        if len(self.results) == 0:
            raise Exception("Run fit() first")

        print("\n=== ARIMA Model Comparison ===\n")

        for name, res in self.results.items():
            print(f"{name} | order={res['order']} | AIC={res['aic']:.4f} | BIC={res['bic']:.4f}")

    # Best model by AIC
    def best_model(self, criterion="aic"):

        if len(self.results) == 0:
            raise Exception("Run fit() first")

        if criterion not in ["aic", "bic"]:
            raise ValueError("criterion must be 'aic' or 'bic'")

        best_name = None
        best_score = np.inf

        for name, res in self.results.items():

            score = res[criterion]

            if score < best_score:
                best_score = score
                best_name = name

        return best_name, self.results[best_name]

    # Get predictions
    def get_fitted(self, name):
        return self.results[name]["fitted_values"]

    def test_rmse(self, model_name):

        res = self.results[model_name]

        fitted = np.array(res["model"].fittedvalues)
        actual = np.array(res["model"].data.endog)

        min_len = min(len(fitted), len(actual))

        rmse = np.sqrt(mean_squared_error(
            actual[:min_len],
            fitted[:min_len]
        ))

        return rmse

    def test_forecast_rmse(self, model_name, train_ratio=0.8):

        if model_name not in self.results:
            raise Exception("Model not fitted")

        series = self.series
        split = int(len(series) * train_ratio)

        train = series[:split]
        test = series[split:]

        order = self.results[model_name]["order"]

        from statsmodels.tsa.arima.model import ARIMA

        model = ARIMA(train, order=order)
        fitted = model.fit()

        forecast = fitted.forecast(steps=len(test))

        rmse = np.sqrt(mean_squared_error(test, forecast))

        return rmse

    def test_residuals(self, model_name):

        if model_name not in self.results:
            raise Exception("Model not fitted")

        res = self.results[model_name]
        residuals = np.array(res["model"].resid)

        return {
            "mean": round(float(np.mean(residuals)), 5),
            "std": round(float(np.std(residuals)), 5),
            "skew": round(float(skew(residuals)), 5),
            "kurtosis": round(float(kurtosis(residuals)), 5)
        }

    def rank_models(self):
        aic_rank = sorted(self.results.items(), key=lambda x: x[1]["aic"])

        bic_rank = sorted(self.results.items(), key=lambda x: x[1]["bic"])

        return {
            "aic_rank": [(k, v["aic"]) for k, v in aic_rank],
            "bic_rank": [(k, v["bic"]) for k, v in bic_rank]
        }

    def run_tests(self, model_name, train_ratio=0.8):

        return {
            "model": model_name,
            "rmse_in_sample": round(float(self.test_rmse(model_name)), 5),
            "rmse_forecast": round(float(self.test_forecast_rmse(model_name, train_ratio)), 5),
            "residual_stats": self.test_residuals(model_name)
        }