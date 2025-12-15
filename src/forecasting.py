import pandas as pd
import numpy as np
from prophet import Prophet

class SalesForecaster:
    def __init__(self, df):
        self.df = df
        
    def prepare_data(self, store_id, dept_id=None):
        """
        Prepares data for Prophet (ds, y format).
        """
        if dept_id:
            subset = self.df[(self.df['Store'] == store_id) & (self.df['Dept'] == dept_id)]
        else:
            subset = self.df[self.df['Store'] == store_id]
            # Aggregate if forecasting for whole store
            subset = subset.groupby('Date')['Weekly_Sales'].sum().reset_index()
            
        data = subset[['Date', 'Weekly_Sales']].rename(columns={'Date': 'ds', 'Weekly_Sales': 'y'})
        
        # Add regressors if available in subset (e.g. CPI, Unemployment)
        # Note: We need to merge these back if we aggregated.
        # For simplicity, we'll stick to univariate for the base implementation, 
        # but the prompt asked to incorporate external factors.
        
        # Let's try to include CPI/Unemployment/Fuel_Price if possible.
        # If we aggregated by Store, we can take mean of these factors (they are usually constant per store/date)
        if dept_id is None:
             external = self.df[self.df['Store'] == store_id].groupby('Date')[['CPI', 'Unemployment', 'Fuel_Price', 'IsHoliday']].first().reset_index()
             data = pd.merge(data, external, left_on='ds', right_on='Date', how='left').drop('Date', axis=1)
        else:
             # Just copy over
             external_cols = ['CPI', 'Unemployment', 'Fuel_Price', 'IsHoliday']
             data[external_cols] = subset[external_cols].values
             
        return data

    def forecast(self, store_id, dept_id=None, periods=12):
        """
        Trains Prophet model and forecasts.
        """
        data = self.prepare_data(store_id, dept_id)
        
        if len(data) < 20:
            print(f"Not enough data to forecast for Store {store_id} Dept {dept_id}")
            return None, None
            
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        model.add_regressor('CPI')
        model.add_regressor('Unemployment')
        model.add_regressor('Fuel_Price')
        model.add_regressor('IsHoliday')
        
        model.fit(data)
        
        future = model.make_future_dataframe(periods=periods, freq='W')
        
        # We need to provide future values for regressors. 
        # In a real scenario, we'd forecast these too. 
        # Here, we will just forward fill the last known values or use a simple trend.
        # For simplicity, we forward fill.
        last_row = data.iloc[-1]
        for col in ['CPI', 'Unemployment', 'Fuel_Price', 'IsHoliday']:
            future[col] = last_row[col] # Naive assumption
            
        forecast = model.predict(future)
        
        return model, forecast
