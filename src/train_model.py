import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
import joblib
import os

# 1. Define paths dynamically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'olist_synthetic_orders.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'late_delivery_model.pkl')

def train_pipeline():
    print("1. Ingesting E-Commerce Data...")
    df = pd.read_csv(DATA_PATH)
    
    # 2. Feature Selection: What business metrics impact delivery?
    X = df[['freight_value', 'product_price', 'distance_km']]
    y = df['is_late']
    
    print("2. Splitting Data (80% Training, 20% Testing)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("3. Architecting the ML Pipeline...")
    # A Pipeline ensures data is scaled properly before hitting the model
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42))
    ])
    
    print("4. Training the Random Forest Engine...")
    pipeline.fit(X_train, y_train)
    
    print("5. Validating Predictive Metrics...")
    # We use predict_proba to get confidence percentages, required for ROC-AUC
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("-" * 40)
    print(f"Validation ROC-AUC Score: {roc_auc:.3f}")
    print("Target Benchmark on Full Olist Dataset: 0.711")
    print("-" * 40)
    
    print("6. Exporting Model Artifact...")
    # Save the trained brain so we don't have to retrain it every time
    joblib.dump(pipeline, MODEL_PATH)
    print(f"SUCCESS: Pipeline saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_pipeline()