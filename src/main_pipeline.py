import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.anomaly_detection import AnomalyDetector
from src.segmentation import StoreSegmenter
from src.market_basket import MarketBasketAnalyzer
from src.forecasting import SalesForecaster
import warnings

warnings.filterwarnings('ignore')

def main():
    print("=== Integrated Retail Analytics Pipeline ===")
    
    # 1. Data Loading
    loader = DataLoader()
    df = loader.load_data()
    
    # 2. Preprocessing
    print("\n--- Preprocessing ---")
    preprocessor = DataPreprocessor(df)
    df_clean = preprocessor.preprocess()
    print("Preprocessing complete.")
    
    # 3. Anomaly Detection
    print("\n--- Anomaly Detection ---")
    detector = AnomalyDetector(df_clean)
    iqr_outliers = detector.detect_iqr_outliers()
    iso_outliers = detector.detect_isolation_forest()
    
    # 4. Customer Segmentation
    print("\n--- Customer Segmentation ---")
    segmenter = StoreSegmenter(df_clean)
    segmented_data, sil_score = segmenter.segment_stores(k=3)
    print(f"Segmentation complete. Silhouette Score: {sil_score:.4f}")
    print(segmented_data[['Weekly_Sales_mean', 'Size_first', 'Cluster']].head())
    
    # 5. Market Basket Analysis
    print("\n--- Market Basket Analysis ---")
    basket_analyzer = MarketBasketAnalyzer(df_clean)
    rules = basket_analyzer.analyze_associations(min_support=0.01, min_threshold=1.1)
    if rules is not None and not rules.empty:
        print("Top 5 Association Rules:")
        print(rules.sort_values('lift', ascending=False).head(5)[['antecedents', 'consequents', 'lift', 'confidence']])
    else:
        print("No strong associations found with current thresholds.")
        
    # 6. Demand Forecasting
    print("\n--- Demand Forecasting ---")
    forecaster = SalesForecaster(df_clean)
    store_id = 1
    print(f"Forecasting for Store {store_id}...")
    model, forecast = forecaster.forecast(store_id=store_id, periods=12)
    
    if forecast is not None:
        print("Forecast (next 5 weeks):")
        print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(5))
        
    print("\n=== Pipeline Complete ===")

if __name__ == "__main__":
    main()
