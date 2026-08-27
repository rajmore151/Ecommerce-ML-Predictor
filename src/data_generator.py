import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'olist_synthetic_orders.csv')

def generate_ecommerce_data(num_records=10000):
    print(f"Generating {num_records} highly correlated e-commerce records...")
    np.random.seed(42)
    
    # 1. Generate Base Features
    distance_km = np.random.uniform(5, 3000, num_records)
    freight_value = np.random.uniform(10, 200, num_records)
    product_price = np.random.uniform(20, 1000, num_records)
    
    # 2. Inject Real-World Logistics Logic
    # High distance + low freight value = High risk of being late
    delay_risk = (distance_km / 1000) - (freight_value / 50) + np.random.normal(0, 0.5, num_records)
    
    # Convert risk to a probability (Sigmoid function)
    probability_late = 1 / (1 + np.exp(-delay_risk))
    
    # Target Variable: 1 if Late, 0 if On Time
    is_late = (np.random.rand(num_records) < probability_late).astype(int)
    
    # 3. Create realistic delivery days based on the 'is_late' flag
    estimated_days = (distance_km / 150) + np.random.uniform(2, 7, num_records)
    
    # If late, add 1 to 10 days. If on time, subtract 0 to 4 days.
    actual_days = np.where(
        is_late == 1, 
        estimated_days + np.random.uniform(1, 10, num_records), 
        estimated_days - np.random.uniform(0, 4, num_records)
    )
    
    df = pd.DataFrame({
        'order_id': [f"ORD_{i}" for i in range(100000, 100000 + num_records)],
        'freight_value': round(pd.Series(freight_value), 2),
        'product_price': round(pd.Series(product_price), 2),
        'distance_km': round(pd.Series(distance_km), 2),
        'estimated_delivery_days': round(pd.Series(estimated_days), 0),
        'actual_delivery_days': round(pd.Series(actual_days), 0),
        'is_late': is_late
    })
    
    df.to_csv(DATA_PATH, index=False)
    print(f"SUCCESS: Data saved to {DATA_PATH}")

if __name__ == "__main__":
    generate_ecommerce_data()