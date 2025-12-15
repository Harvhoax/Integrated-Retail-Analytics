import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Add parent directory to path to import src when running from subfolder or root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.anomaly_detection import AnomalyDetector
from src.segmentation import StoreSegmenter
from src.market_basket import MarketBasketAnalyzer
from src.forecasting import SalesForecaster

# Page Config
st.set_page_config(page_title="Retail Analytics Dashboard", layout="wide")

st.title("🛒 Integrated Retail Analytics Dashboard")
st.markdown("Optimization, Anomaly Detection, Segmentation, and Forecasting")

# --- 1. Load Data ---
@st.cache_data
def load_and_preprocess_data():
    loader = DataLoader()
    df = loader.load_data()
    preprocessor = DataPreprocessor(df)
    df_clean = preprocessor.preprocess()
    return df_clean

with st.spinner('Loading and Preprocessing Data...'):
    df = load_and_preprocess_data()
    
st.success(f"Data Loaded: {df.shape[0]} records")

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["Anomaly Detection", "Customer Segmentation", "Market Basket Analysis", "Demand Forecasting"])

# --- Tab 1: Anomaly Detection ---
with tab1:
    st.header("Anomaly Detection")
    st.write("Detecting unusual sales patterns.")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        method = st.radio("Select Method", ["Statistical (IQR)", "Isolation Forest"])
    
    detector = AnomalyDetector(df)
    
    if method == "Statistical (IQR)":
        outliers = detector.detect_iqr_outliers()
        st.metric("Outliers Found", len(outliers))
        
        # Plot
        fig = px.scatter(df.sample(5000), x='Date', y='Weekly_Sales', title="Weekly Sales Distribution (Sample)", opacity=0.3)
        # Add outliers
        fig.add_trace(go.Scatter(x=outliers['Date'], y=outliers['Weekly_Sales'], mode='markers', marker=dict(color='red'), name='Anomaly'))
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        # User input for contamination
        contamination = st.slider("Contamination", 0.01, 0.1, 0.01)
        if st.button("Run Isolation Forest"):
             outliers = detector.detect_isolation_forest(contamination=contamination)
             st.metric("Anomalies Found", len(outliers))
             
             fig = px.scatter(outliers, x='Date', y='Weekly_Sales', color='Unemployment', title="Anomalies Found by Isolation Forest")
             st.plotly_chart(fig, use_container_width=True)

# --- Tab 2: Segmentation ---
with tab2:
    st.header("Customer/Store Segmentation")
    st.write("Segmenting stores based on features alike Sales, Markdowns, and Size.")
    
    k = st.slider("Number of Clusters (k)", 2, 10, 3)
    
    segmenter = StoreSegmenter(df)
    segmented_data, score = segmenter.segment_stores(k=k)
    
    st.metric("Silhouette Score", f"{score:.4f}")
    
    x_axis = st.selectbox("X Axis", segmented_data.columns, index=0)
    y_axis = st.selectbox("Y Axis", segmented_data.columns, index=1)
    
    fig_seg = px.scatter(segmented_data, x=x_axis, y=y_axis, color='Cluster', size='Size_first', hover_data=['Weekly_Sales_mean'], title="Store Segments")
    st.plotly_chart(fig_seg, use_container_width=True)
    
    st.dataframe(segmented_data.head())

# --- Tab 3: Market Basket ---
with tab3:
    st.header("Market Basket Analysis")
    st.write("Inferring product associations from departmental sales.")
    
    min_support = st.slider("Min Support", 0.01, 0.2, 0.05)
    min_lift = st.slider("Min Lift", 1.0, 5.0, 1.1)
    
    if st.button("Run Analysis"):
        mba = MarketBasketAnalyzer(df)
        rules = mba.analyze_associations(min_support=min_support, min_threshold=min_lift)
        
        if rules is not None and not rules.empty:
            st.write("Top Association Rules")
            st.dataframe(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].sort_values('lift', ascending=False))
        else:
            st.warning("No rules found with current thresholds.")

# --- Tab 4: Forecasting ---
with tab4:
    st.header("Demand Forecasting")
    st.write("Forecasting weekly sales for a specific store.")
    
    store_id = st.selectbox("Select Store", sorted(df['Store'].unique()))
    periods = st.slider("Weeks to Forecast", 1, 52, 12)
    
    if st.button("Generate Forecast"):
        forecaster = SalesForecaster(df)
        with st.spinner("Training Prophet Model..."):
             model, forecast = forecaster.forecast(store_id=store_id, periods=periods)
        
        if forecast is not None:
            fig_fc = px.line(forecast, x='ds', y='yhat', title=f"Sales Forecast for Store {store_id}")
            fig_fc.add_scatter(x=forecast['ds'], y=forecast['yhat_lower'], mode='lines', line=dict(width=0), showlegend=False)
            fig_fc.add_scatter(x=forecast['ds'], y=forecast['yhat_upper'], mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(0,100,80,0.2)', name='Confidence Interval')
            
            # Overlay actuals if possible (need to filter df again)
            actuals = df[df['Store'] == store_id].groupby('Date')['Weekly_Sales'].sum().reset_index()
            fig_fc.add_scatter(x=actuals['Date'], y=actuals['Weekly_Sales'], mode='markers', name='Actual', marker=dict(color='black', size=2))
            
            st.plotly_chart(fig_fc, use_container_width=True)
            st.write(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())
        else:
            st.error("Forecast failed (insufficient data).")
