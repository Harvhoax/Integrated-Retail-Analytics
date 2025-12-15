import pandas as pd
import numpy as np

class DataPreprocessor:
    def __init__(self, df):
        self.df = df
        
    def handle_missing_values(self):
        """Handles missing values in the dataset."""
        # MarkDowns: Missing values likely indicate no markdown was active, so impute with 0
        markdown_cols = ['MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5']
        self.df[markdown_cols] = self.df[markdown_cols].fillna(0)
        
        # CPI and Unemployment: Forward fill usually works well for time series econ data
        self.df['CPI'] = self.df['CPI'].fillna(method='ffill')
        self.df['Unemployment'] = self.df['Unemployment'].fillna(method='ffill')
        
        return self.df

    def feature_engineering(self):
        """Creates new features from existing columns."""
        # Date features
        self.df['Year'] = self.df['Date'].dt.year
        self.df['Month'] = self.df['Date'].dt.month
        self.df['Week'] = self.df['Date'].dt.isocalendar().week
        self.df['Day'] = self.df['Date'].dt.day
        self.df['Quarter'] = self.df['Date'].dt.quarter
        
        # Holiday features
        self.df['IsHoliday'] = self.df['IsHoliday'].astype(int)
        
        # Super Bowl: 12-Feb-10, 11-Feb-11, 10-Feb-12, 08-Feb-13
        # Labor Day: 10-Sep-10, 09-Sep-11, 07-Sep-12, 06-Sep-13
        # Thanksgiving: 26-Nov-10, 25-Nov-11, 23-Nov-12, 29-Nov-13
        # Christmas: 31-Dec-10, 30-Dec-11, 28-Dec-12, 27-Dec-13
        
        # Categorical Encoding
        # Type: A, B, C -> Ordinal or OneHot. Let's do ordinal mapping for simplicity if ordered: A > B > C (usually size)
        type_mapping = {'A': 3, 'B': 2, 'C': 1} 
        self.df['Type_Numeric'] = self.df['Type'].map(type_mapping)
        
        return self.df
        
    def preprocess(self):
        """Runs the full preprocessing pipeline."""
        self.handle_missing_values()
        self.feature_engineering()
        return self.df
