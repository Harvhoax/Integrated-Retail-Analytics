import pandas as pd
import os

class DataLoader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        
    def load_data(self):
        """Loads and merges the datasets."""
        stores_path = os.path.join(self.data_dir, 'stores data-set.csv')
        features_path = os.path.join(self.data_dir, 'Features data set.csv')
        sales_path = os.path.join(self.data_dir, 'sales data-set.csv')
        
        print("Loading data...")
        stores = pd.read_csv(stores_path)
        features = pd.read_csv(features_path)
        sales = pd.read_csv(sales_path)
        
        # Merge datasets
        # Features and Sales merge on Store and Date
        # Stores merge on Store
        
        # Merge 1: Sales + Stores
        df = pd.merge(sales, stores, on='Store', how='left')
        
        # Merge 2: + Features
        # Note: Features has Store, Date. Sales has Store, Date.
        # We need to ensure Date is consistent.
        
        # Convert Date to datetime
        # Assuming format is DD/MM/YYYY based on inspection
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
        features['Date'] = pd.to_datetime(features['Date'], dayfirst=True)
        
        df = pd.merge(df, features, on=['Store', 'Date', 'IsHoliday'], how='left')
        
        print(f"Data loaded. Shape: {df.shape}")
        return df

if __name__ == "__main__":
    loader = DataLoader()
    df = loader.load_data()
    print(df.head())
