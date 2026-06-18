import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .model import PerformancePredictor

def train_model(data_path: str, target_col: str = 'ipc_single', epochs: int = 50, batch_size: int = 64, lr: float = 0.001):
    # 1. Load Data
    df = pd.read_csv(data_path)
    
    # Drop rows with NaN if any
    df = df.dropna()
    
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values.reshape(-1, 1)
    
    # 2. Split and Scale
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train = scaler_x.fit_transform(X_train)
    X_val = scaler_x.transform(X_val)
    
    y_train = scaler_y.fit_transform(y_train)
    y_val = scaler_y.transform(y_val)
    
    # 3. Create PyTorch Datasets
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 4. Initialize Model
    input_dim = X.shape[1]
    model = PerformancePredictor(input_dim=input_dim, hidden_dims=[128, 64, 32], dropout_rate=0.2)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # 5. Training Loop
    best_val_loss = float('inf')
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
            
        train_loss /= len(train_loader.dataset)
        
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
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss (MSE): {train_loss:.4f} | Val Loss (MSE): {val_loss:.4f}")
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save best model
            save_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models", "saved_models")
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_dir, "best_pytorch_model.pth"))
                    
    print(f"Training Complete. Best Validation Loss: {best_val_loss:.4f}")
    return model, scaler_x, scaler_y, train_losses, val_losses

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "clean_data.csv")
    if os.path.exists(data_path):
        train_model(data_path)
    else:
        print(f"Data not found at {data_path}. Please run EDA and Data Cleaning notebook first.")
