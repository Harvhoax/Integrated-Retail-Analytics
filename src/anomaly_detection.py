import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from scipy import stats

class AnomalyDetector:
    def __init__(self, df):
        self.df = df
        
    def detect_iqr_outliers(self, column='Weekly_Sales', multiplier=1.5):
        """
        Detects outliers using the IQR method.
        """
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        outliers = self.df[(self.df[column] < lower_bound) | (self.df[column] > upper_bound)]
        print(f"IQR Outliers found: {len(outliers)}")
        return outliers

    def detect_isolation_forest(self, features=['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment'], contamination=0.01):
        """
        Detects anomalies using Isolation Forest.
        """
        print("Training Isolation Forest...")
        feature_df = self.df[features].dropna()
        
        model = IsolationForest(contamination=contamination, random_state=42)
        feature_df['anomaly_score'] = model.fit_predict(feature_df)
        
        # -1 indicates anomaly, 1 indicates normal
        anomalies_indices = feature_df[feature_df['anomaly_score'] == -1].index
        anomalies = self.df.loc[anomalies_indices]
        
        print(f"Isolation Forest Anomalies found: {len(anomalies)}")
        
        return anomalies
        
    def plot_anomalies(self, outliers, column='Weekly_Sales', title="Anomalies"):
        """
        Plots the time series with anomalies highlighted.
        """
        plt.figure(figsize=(15, 6))
        plt.plot(self.df['Date'], self.df[column], color='blue', alpha=0.5, label='Normal')
        
        # Ensure outliers are aligned with the date
        if 'Date' in outliers.columns:
             plt.scatter(outliers['Date'], outliers[column], color='red', label='Anomaly', s=10)
        
        plt.title(title)
        plt.legend()
        plt.show() # In a notebook this displays nicely
