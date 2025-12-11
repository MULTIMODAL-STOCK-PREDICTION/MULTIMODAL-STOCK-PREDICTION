import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
import logging
import os
import warnings
from sklearn.exceptions import ConvergenceWarning

# Suppress ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from data_loader import load_financial_data, load_sentiment_data, merge_data
from feature_engineering import add_technical_indicators
from models import BaselineModel, RandomForestModel, XGBoostModel, LSTM
from visualization import plot_model_comparison, plot_feature_importance, plot_predictions, plot_training_history, plot_train_test_history
from tuning import tune_random_forest, tune_xgboost
from feature_selection import select_features

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def prepare_data(ticker, start_date, end_date, sentiment_file):
    # 1. Load Data
    financial_df = load_financial_data(ticker, start_date, end_date)
    sentiment_df = load_sentiment_data(sentiment_file)
    
    if financial_df is None or sentiment_df is None:
        logger.error("Failed to load data.")
        return None
        
    # 2. Merge Data
    merged_df = merge_data(financial_df, sentiment_df, ticker)
    
    # 3. Feature Engineering
    df = add_technical_indicators(merged_df)
    
    return df

from sklearn.model_selection import TimeSeriesSplit

def train_evaluate_models(df, ticker, epochs=50, tune=False, select_features_flag=False):
    # Features to use
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 
                'RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Lower', 
                'SMA_50', 'SMA_200', 'Daily_Return',
                'Sentiment_Skoru', 'Pozitif_Olasilik', 'Negatif_Olasilik', 'Haber_Sayisi']
    
    target = 'Target'
    
    # Drop rows with NaNs
    df = df.dropna()
    
    X = df[features]
    y = df[target]
    
    # 1. Hold-out Test Split (Last 20% for testing to respect time order)
    test_size = int(len(df) * 0.2)
    X_train_val = X.iloc[:-test_size]
    y_train_val = y.iloc[:-test_size]
    X_test = X.iloc[-test_size:]
    y_test = y.iloc[-test_size:]
    
    # Scale Data
    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Feature Selection
    selected_feature_names = features
    if select_features_flag:
        selected_feature_names, selector = select_features(X_train_val_scaled, y_train_val, features, max_features=10)
        X_train_val_scaled = selector.transform(X_train_val_scaled)
        X_test_scaled = selector.transform(X_test_scaled)
        
    # Hyperparameter Tuning
    best_rf_params = {}
    best_xgb_params = {}
    
    if tune:
        logger.info(f"[{ticker}] Starting Hyperparameter Tuning...")
        # Tune Random Forest
        best_rf_model = tune_random_forest(X_train_val_scaled, y_train_val)
        best_rf_params = best_rf_model.get_params()
        
        # Tune XGBoost
        best_xgb_model = tune_xgboost(X_train_val_scaled, y_train_val)
        best_xgb_params = best_xgb_model.get_params()
        
    # 2. Cross-Validation (TimeSeriesSplit)
    tscv = TimeSeriesSplit(n_splits=5)
    
    # Store histories for averaging
    # We will just store Validation (Test in CV context) accuracy for the CV plot
    cv_histories = {
        'Logistic Regression': [],
        'Random Forest': [],
        'XGBoost': [],
        'LSTM': []
    }
    
    logger.info(f"[{ticker}] Starting 5-Fold TimeSeriesSplit CV on {len(X_train_val)} samples...")
    
    fold = 1
    for train_index, val_index in tscv.split(X_train_val_scaled):
        logger.info(f"[{ticker}] Fold {fold}/5")
        
        X_train_fold, X_val_fold = X_train_val_scaled[train_index], X_train_val_scaled[val_index]
        y_train_fold, y_val_fold = y_train_val.iloc[train_index], y_train_val.iloc[val_index]
        
        # Train Models on Fold
        
        # Logistic Regression
        lr = BaselineModel()
        hist = lr.train_and_log(X_train_fold, y_train_fold, X_val_fold, y_val_fold, epochs=epochs)
        cv_histories['Logistic Regression'].append(hist['test'])
        
        # Random Forest
        if tune:
            rf = RandomForestModel(
                n_estimators=best_rf_params.get('n_estimators', 100),
                max_depth=best_rf_params.get('max_depth', 10)
            )
        else:
            rf = RandomForestModel()
            
        hist = rf.train_and_log(X_train_fold, y_train_fold, X_val_fold, y_val_fold, epochs=epochs)
        cv_histories['Random Forest'].append(hist['test'])
        
        # XGBoost
        if tune:
            xgb_model = XGBoostModel(
                n_estimators=best_xgb_params.get('n_estimators', 100),
                learning_rate=best_xgb_params.get('learning_rate', 0.1),
                max_depth=best_xgb_params.get('max_depth', 5)
            )
        else:
            xgb_model = XGBoostModel()
            
        hist = xgb_model.train_and_log(X_train_fold, y_train_fold, X_val_fold, y_val_fold, epochs=epochs)
        cv_histories['XGBoost'].append(hist['test'])
        
        # LSTM
        # Reshape for LSTM
        X_train_lstm = torch.tensor(X_train_fold).float().unsqueeze(1)
        X_val_lstm = torch.tensor(X_val_fold).float().unsqueeze(1)
        
        # Re-init LSTM with correct input_dim (might have changed due to selection)
        input_dim = X_train_fold.shape[1]
        hidden_dim = 64
        num_layers = 2
        output_dim = 1
        
        lstm_model = LSTM(input_dim, hidden_dim, num_layers, output_dim)
        hist = lstm_model.train_and_log(X_train_lstm, y_train_fold, X_val_lstm, y_val_fold, epochs=epochs)
        cv_histories['LSTM'].append(hist['test'])
        
        fold += 1
        
    # Average Histories (Validation Accuracy)
    avg_histories = {}
    for model_name, histories in cv_histories.items():
        min_len = min(len(h) for h in histories)
        avg_hist = np.mean([h[:min_len] for h in histories], axis=0)
        avg_histories[model_name] = avg_hist
        
    # Plot Average CV Accuracy
    plot_training_history(avg_histories, save_path=f"results/{ticker}_cv_average_accuracy.png")
    
    # 3. Final Training on Full Train+Val Set and Evaluation on Test Set
    logger.info(f"[{ticker}] Retraining on full Train+Val set and evaluating on Test set...")
    
    results = {}
    final_histories = {}
    
    # Logistic Regression
    lr = BaselineModel()
    hist = lr.train_and_log(X_train_val_scaled, y_train_val, X_test_scaled, y_test, epochs=epochs)
    final_histories['Logistic Regression'] = hist
    y_pred_lr = lr.predict(X_test_scaled)
    results['Logistic Regression'] = {
        'Accuracy': accuracy_score(y_test, y_pred_lr),
        'F1 Score': f1_score(y_test, y_pred_lr)
    }
    
    # Random Forest
    if tune:
        logger.info(f"[{ticker}] Using Tuned Random Forest...")
        # Note: best_rf_model is already fitted, IF we wanted to use it directly we couldn't get history.
        # So we MUST retrain a new instance with best params to get the history curve.
        rf = RandomForestModel(
            n_estimators=best_rf_params.get('n_estimators', 100),
            max_depth=best_rf_params.get('max_depth', 10)
        )
    else:
        rf = RandomForestModel()
        
    hist = rf.train_and_log(X_train_val_scaled, y_train_val, X_test_scaled, y_test, epochs=epochs)
    final_histories['Random Forest'] = hist
    rf_model = rf.model
    y_pred_rf = rf.predict(X_test_scaled)
        
    results['Random Forest'] = {
        'Accuracy': accuracy_score(y_test, y_pred_rf),
        'F1 Score': f1_score(y_test, y_pred_rf)
    }
    
    # XGBoost
    if tune:
        logger.info(f"[{ticker}] Using Tuned XGBoost...")
        xgb_model = XGBoostModel(
            n_estimators=best_xgb_params.get('n_estimators', 100),
            learning_rate=best_xgb_params.get('learning_rate', 0.1),
            max_depth=best_xgb_params.get('max_depth', 5)
        )
    else:
        xgb_model = XGBoostModel()
        
    hist = xgb_model.train_and_log(X_train_val_scaled, y_train_val, X_test_scaled, y_test, epochs=epochs)
    final_histories['XGBoost'] = hist
    xgb_final = xgb_model.model
    y_pred_xgb = xgb_model.predict(X_test_scaled)
        
    results['XGBoost'] = {
        'Accuracy': accuracy_score(y_test, y_pred_xgb),
        'F1 Score': f1_score(y_test, y_pred_xgb)
    }
    
    # LSTM
    X_train_val_lstm = torch.tensor(X_train_val_scaled).float().unsqueeze(1)
    X_test_lstm = torch.tensor(X_test_scaled).float().unsqueeze(1)
    
    # Re-init LSTM with correct input_dim (might have changed due to selection)
    input_dim = X_train_val_scaled.shape[1]
    hidden_dim = 64
    num_layers = 2
    output_dim = 1
    
    lstm_model = LSTM(input_dim, hidden_dim, num_layers, output_dim)
    hist = lstm_model.train_and_log(X_train_val_lstm, y_train_val, X_test_lstm, y_test, epochs=epochs)
    final_histories['LSTM'] = hist
    
    lstm_model.eval()
    with torch.no_grad():
        test_outputs = lstm_model(X_test_lstm)
        predicted = (test_outputs > 0.5).float()
        y_pred_lstm = predicted.numpy()
        
    results['LSTM'] = {
        'Accuracy': accuracy_score(y_test, y_pred_lstm),
        'F1 Score': f1_score(y_test, y_pred_lstm)
    }
    
    # Visualizations for Test Set
    plot_model_comparison(results, save_path=f"results/{ticker}_test_model_comparison.png")
    plot_feature_importance(rf_model, selected_feature_names, save_path=f"results/{ticker}_rf_feature_importance.png")
    plot_predictions(y_test, y_pred_rf, title=f"Random Forest (Test Set - {ticker})", save_path=f"results/{ticker}_rf_confusion_matrix.png")
    
    # Plot Train vs Test History
    plot_train_test_history(final_histories, save_path=f"results/{ticker}_train_test_history.png")
    
    return results

if __name__ == "__main__":
    # Configuration
    TICKERS = ["AAPL", "MSFT", "NVDA"]
    START_DATE = "2022-01-01"
    END_DATE = "2023-12-31"
    SENTIMENT_FILE = "data/newsdata/FINAL_Gunluk_Sentiment_Ozet (1).csv"
    EPOCHS = 100
    TUNE = True
    SELECT_FEATURES = True
    
    for TICKER in TICKERS:
        logger.info(f"\n{'='*50}\nStarting pipeline for {TICKER}\n{'='*50}")
        logger.info(f"Configuration: Epochs={EPOCHS}, Tuning={TUNE}, FeatureSelection={SELECT_FEATURES}")
        
        df = prepare_data(TICKER, START_DATE, END_DATE, SENTIMENT_FILE)
        
        if df is not None:
            logger.info(f"Data prepared for {TICKER}. Shape: {df.shape}")
            results = train_evaluate_models(df, TICKER, epochs=EPOCHS, tune=TUNE, select_features_flag=SELECT_FEATURES)
            
            print(f"\nMODEL RESULTS FOR {TICKER}")
            print("-" * 30)
            for model_name, metrics in results.items():
                print(f"{model_name}:")
                for metric_name, value in metrics.items():
                    print(f"  {metric_name}: {value:.4f}")
                print("-" * 20)
        else:
            logger.error(f"Failed to prepare data for {TICKER}")
