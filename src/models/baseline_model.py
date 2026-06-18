import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
import joblib
import os

def train_baseline(data_path: str, target_col: str = 'ipc_single'):
    print("Loading data for baseline training...")
    df = pd.read_csv(data_path).dropna()
    
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest Regressor baseline...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    
    print(f"Baseline Results - MSE: {mse:.4f}, MAPE: {mape:.4f}")
    
    save_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models", "saved_models")
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(rf, os.path.join(save_dir, "baseline_rf.pkl"))
    print("Baseline model saved.")
    
    return rf, mse, mape

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "clean_data.csv")
    if os.path.exists(data_path):
        train_baseline(data_path)
    else:
        print(f"Data not found at {data_path}")
