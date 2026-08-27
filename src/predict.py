import pandas as pd
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'late_delivery_model.pkl')

def predict_delivery():
    print("Loading trained AI model...")
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("Error: Model not found. Did you run train_model.py?")
        return
    
    # Create a test order: Very long distance (2500km), cheap shipping (15.00)
    # The AI should flag this as a high risk for being late.
    new_order = pd.DataFrame({
        'freight_value': [15.00],
        'product_price': [120.00],
        'distance_km': [2500.00]
    })
    
    print("\nAnalyzing New Order Parameters:")
    print(new_order.to_string(index=False))
    
    # Run the prediction
    prediction = model.predict(new_order)[0]
    probability = model.predict_proba(new_order)[0][1] * 100
    
    print("-" * 45)
    if prediction == 1:
        print(f"🚨 ALERT: Order predicted to be LATE ({probability:.1f}% confidence)")
    else:
        print(f"✅ SUCCESS: Order predicted ON TIME ({(100 - probability):.1f}% confidence)")
    print("-" * 45)

if __name__ == "__main__":
    predict_delivery()