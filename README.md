# Estimating Isolated Performance using Neural Networks

This repository contains an end-to-end Machine Learning pipeline designed to accurately predict the isolated performance (Instructions Per Cycle - `ipc_single`) of an application while it is running in a multi-program execution environment (where it experiences interference at shared resources like LLC and main memory).

The architecture and goals are heavily inspired by the paper: *"A Neural Network to Estimate Isolated Performance from Multi-Program Execution" (Lurbe et al.)*. Our deeply tuned PyTorch architecture significantly outperforms the baseline metrics reported in the academic paper (achieving ~1.4% MSE).

## 🚀 The Pipeline

The machine learning pipeline is structured into several robust, reproducible steps:

1. **Exploratory Data Analysis (EDA) & Cleaning (`01_EDA_and_Data_Cleaning.ipynb`)**
   - **Visualizations**: Histograms and correlation matrices identify how resource contention variables (`own_BW`, `ipc_multi`, etc.) impact the isolated IPC.
   - **Outlier Removal**: Automatically detects and purges extreme anomalies using an **Isolation Forest** (with Boxplot verification before and after cleaning).
   - **Export**: Generates the final, pristine `data/processed/clean_data.csv`.

2. **Modeling & Benchmarking (`02_Modeling_and_Benchmarking.ipynb`)**
   - **Baselines**: Trains a classic `RandomForestRegressor` to establish a performance floor.
   - **Deep Learning**: Trains a custom Multi-Layer Perceptron (MLP) built in PyTorch to capture the complex, non-linear degradation of performance caused by multi-tenant resource interference.
   - **Metrics Tracking**: Automatically tracks the `MSE` (Mean Squared Error) and generates beautiful Learning Curves to monitor convergence and protect against overfitting.

3. **Hyperparameter Tuning (`src/models/tune.py`)**
   - Implements **Optuna**, the industry standard for Bayesian hyperparameter optimization.
   - Dynamically searches across network depths, widths, learning rates, batch sizes, and dropout probabilities to discover the absolute best network architecture.
   - Uses `MedianPruner` to kill underperforming trials early and save compute time.

## 📂 Project Structure

```text
estimate-isolated-performance-using-nn/
├── data/
│   ├── raw/                 # Original uncleaned datasets
│   └── processed/           # Final cleaned dataset used for training
├── models/
│   └── saved_models/        # Serialized best models (.pth, .pkl)
├── notebooks/
│   ├── 01_EDA_and_Data_Cleaning.ipynb
│   └── 02_Modeling_and_Benchmarking.ipynb
├── src/
│   ├── data/
│   │   ├── data_loader.py   # Utilities to ingest multi-file raw data
│   │   └── preprocess.py    # Outlier detection pipelines (Z-Score, iForest, LOF)
│   └── models/
│       ├── model.py         # PyTorch nn.Module architecture
│       ├── train.py         # Training loop, validation, and curve plotting
│       ├── tune.py          # Optuna hyperparameter sweeps
│       └── baseline_model.py# Random forest baseline setup
├── requirements.txt         # Project dependencies
└── README.md
```

## 🛠️ Setup & Execution

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the EDA and Data Cleaning Pipeline:**
   Execute `notebooks/01_EDA_and_Data_Cleaning.ipynb` to process the raw datasets.

3. **Train Models:**
   Execute `notebooks/02_Modeling_and_Benchmarking.ipynb` to benchmark the Random Forest against the PyTorch neural network.

4. **Tune Hyperparameters:**
   Execute the tuning script directly from the root to find new optimal architectures:
   ```bash
   python -m src.models.tune
   ```
