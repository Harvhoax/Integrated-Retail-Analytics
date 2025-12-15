import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

class MarketBasketAnalyzer:
    def __init__(self, df):
        self.df = df
        
    def infer_transactions(self):
        """
        Since we don't have individual transaction usage, we infer "baskets" 
        by grouping Sales by Store, Date, and Dept.
        Concept: Departments bought together in the same store on the same week 
        are part of the same "Shopping Trip".
        """
        # We need a pivot table: Index=(Store, Date), Columns=Dept, Values=1 (if sales > 0)
        
        print("Inferring transactions from Store-Date-Dept sales...")
        
        # Filter for positive sales
        sales_data = self.df[self.df['Weekly_Sales'] > 0]
        
        # Create basket
        basket = (sales_data.groupby(['Store', 'Date', 'Dept'])['Weekly_Sales']
                  .count().unstack().reset_index().fillna(0)
                  .set_index(['Store', 'Date']))
        
        # Encode: Any sale > 0 is 1
        def encode_units(x):
            if x <= 0:
                return 0
            if x >= 1:
                return 1
        
        basket_sets = basket.applymap(encode_units)
        
        return basket_sets
        
    def analyze_associations(self, min_support=0.05, metric="lift", min_threshold=1):
        """
        Runs Apriori and Association Rules.
        """
        basket_sets = self.infer_transactions()
        
        # Apriori
        # Note: Dept columns are integers, might need to convert to string names if we had them.
        # We will return Dept IDs.
        
        print(f"Running Apriori with min_support={min_support}...")
        try:
            frequent_itemsets = apriori(basket_sets, min_support=min_support, use_colnames=True)
        except MemoryError:
            print("Memory Error in Apriori. Try increasing min_support.")
            return None
            
        if frequent_itemsets.empty:
            print("No frequent itemsets found.")
            return pd.DataFrame()
            
        print(f"Generating rules with {metric} >= {min_threshold}...")
        rules = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
        
        return rules
