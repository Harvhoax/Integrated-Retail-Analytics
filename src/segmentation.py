import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples

class StoreSegmenter:
    def __init__(self, df):
        self.df = df
        
    def prepare_segmentation_data(self):
        """
        Aggregates data by Store to create features for segmentation.
        """
        # Feature ideas:
        # - Average Weekly Sales
        # - Standard Deviation of Sales (volatility)
        # - Average Markdown
        # - Size
        # - Type (Numeric)
        
        agg_features = {
            'Weekly_Sales': ['mean', 'std'],
            'MarkDown1': 'mean',
            'MarkDown2': 'mean', 
            'MarkDown3': 'mean',
            'MarkDown4': 'mean', 
            'MarkDown5': 'mean',
            'Size': 'first', # Size is constant per store
            'Type_Numeric': 'first' # Type is constant
        }
        
        # Group by Store (not Dept, as we want to segment Stores first)
        segment_df = self.df.groupby('Store').agg(agg_features)
        
        # Flatten MultiIndex columns
        segment_df.columns = ['_'.join(col).strip() for col in segment_df.columns.values]
        
        # Fill NA (if any std is nan due to single record)
        segment_df = segment_df.fillna(0)
        
        return segment_df
        
    def segment_stores(self, k=3):
        """
        Performs K-Means clustering.
        """
        data = self.prepare_segmentation_data()
        
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(data_scaled)
        
        data['Cluster'] = clusters
        
        score = silhouette_score(data_scaled, clusters)
        print(f"Silhouette Score (k={k}): {score:.4f}")
        
        return data, score
        
    def visualize_clusters(self, data, x_col='Weekly_Sales_mean', y_col='Size_first'):
        """
        Visualizes the clusters.
        """
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=data, x=x_col, y=y_col, hue='Cluster', palette='viridis', s=100)
        plt.title('Store Segments')
        plt.show()
