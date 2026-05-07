import pandas as pd
import requests

class Datahandler:
    def __init__(self, url):
        response = requests.get(url)
        data = response.json()

        rows = data['StatisticSearch']['row']
        df = pd.DataFrame(rows)

        df['TIME'] = pd.to_datetime(df['TIME'])
        df['DATA_VALUE'] = df['DATA_VALUE'].astype(float)

        df['TIME'] = pd.to_datetime(df['TIME'])
        df['DATA_VALUE'] = pd.to_numeric(df['DATA_VALUE'])
        df = df.sort_values('TIME')

        self.rates = df['DATA_VALUE'].values
        self.dates = df['TIME'].values

    def get_rates(self):
        return self.rates
    def get_dates(self):
        return self.dates