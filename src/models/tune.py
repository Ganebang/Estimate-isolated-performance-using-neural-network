import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import os
import optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.models.model import PerformancePredictor

def load_and_preprocess(data_path: str, target_col: str = 'ipc_single'):
    df = pd.read_csv(data_path).dropna()
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values.reshape(-1, 1)
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train = scaler_x.fit_transform(X_train)
    X_val = scaler_x.transform(X_val)
    y_train = scaler_y.fit_transform(y_train)
    y_val = scaler_y.transform(y_val)
    
    return X_train, X_val, y_train, y_val, scaler_x, scaler_y

def objective(trial, X_train, X_val, y_train, y_val):
    # 1. Hyperparameter Space
    n_layers = trial.suggest_int('n_layers', 1, 4)
    hidden_dims = []
    for i in range(n_layers):
        hidden_dims.append(trial.suggest_int(f'n_units_l{i}', 32, 256, step=32))
        
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [64, 128, 256])
    
    # 2. Datasets & Loaders
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 3. Model Setup
    input_dim = X_train.shape[1]
    model = PerformancePredictor(input_dim=input_dim, hidden_dims=hidden_dims, dropout_rate=dropout_rate)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # 4. Training Loop with Pruning
    epochs = 30
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        # Report for Pruning
        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
    return val_loss

def run_tuning(data_path: str, n_trials: int = 20):
    print("Loading data for Optuna tuning...")
    X_train, X_val, y_train, y_val, _, _ = load_and_preprocess(data_path)
    
    study = optuna.create_study(direction='minimize', pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))
    
    print(f"Starting Hyperparameter Optimization for {n_trials} trials...")
    study.optimize(lambda trial: objective(trial, X_train, X_val, y_train, y_val), n_trials=n_trials)
    
    print("\nBest Trial:")
    trial = study.best_trial
    print(f"  Validation MSE: {trial.value:.4f}")
    print("  Best Hyperparameters:")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
        
    # Save the study results
    save_dir = os.path.join(os.path.dirname(__file__), "..", "..", "reports", "learning_curves")
    os.makedirs(save_dir, exist_ok=True)
    df = study.trials_dataframe()
    df.to_csv(os.path.join(save_dir, "optuna_trials.csv"), index=False)
    print("Optuna trials saved to reports/learning_curves/optuna_trials.csv")

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "clean_data.csv")
    if os.path.exists(data_path):
        run_tuning(data_path)
    else:
        print(f"Data not found at {data_path}")
