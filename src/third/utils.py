"""
Shared utilities for ML model training
Contains common functions for data processing, evaluation, and visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, roc_curve, auc
)
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = r'c:\Users\m_ali\Desktop\projects\MULTIMODAL-STOCK-PREDICTION\data\newsdata\ML_Classification_Dataset (1).csv'
OUTPUT_DIR = 'src/third/output'
RANDOM_STATE = 42

# Create output directory
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def load_data(filepath=DATA_PATH):
    """Load and perform initial inspection of the dataset"""
    print("="*80)
    print("Loading Dataset")
    print("="*80)
    
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    return df

def preprocess_data(df):
    """Preprocess the dataset"""
    print("\n" + "="*80)
    print("Data Preprocessing")
    print("="*80)
    
    df_processed = df.copy()
    
    # Drop Tarih column
    if 'Tarih' in df_processed.columns:
        print("\nDropping 'Tarih' column...")
        df_processed = df_processed.drop('Tarih', axis=1)
    
    # Encode Hisse_Adi
    if 'Hisse_Adi' in df_processed.columns:
        print("Encoding 'Hisse_Adi' column using LabelEncoder...")
        le = LabelEncoder()
        df_processed['Hisse_Adi'] = le.fit_transform(df_processed['Hisse_Adi'])
        
        joblib.dump(le, f"{OUTPUT_DIR}/label_encoder.pkl")
        print(f"Label encoder saved to {OUTPUT_DIR}/label_encoder.pkl")
    
    # Handle missing values
    initial_rows = len(df_processed)
    df_processed = df_processed.dropna()
    dropped_rows = initial_rows - len(df_processed)
    print(f"\nDropped {dropped_rows} rows with missing values")
    print(f"Remaining rows: {len(df_processed)}")
    
    # Check target distribution
    if 'Yukselecek_Mi' in df_processed.columns:
        print("\nTarget variable distribution:")
        print(df_processed['Yukselecek_Mi'].value_counts())
    
    return df_processed

def prepare_features(df):
    """Separate features and target, and scale features"""
    print("\n" + "="*80)
    print("Feature Preparation")
    print("="*80)
    
    X = df.drop('Yukselecek_Mi', axis=1)
    y = df['Yukselecek_Mi']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Feature scaling
    print("\nApplying StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    joblib.dump(scaler, f"{OUTPUT_DIR}/scaler.pkl")
    print(f"Scaler saved to {OUTPUT_DIR}/scaler.pkl")
    
    return X_scaled, y

def split_dataset(X, y):
    """Split dataset into train, validation, and test sets"""
    print("\n" + "="*80)
    print("Dataset Splitting")
    print("="*80)
    
    # Split: 60% train, 20% validation, 20% test
    # First split: 60% train, 40% temp (validation + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, 
        test_size=0.40,  # 40% for validation + test
        random_state=RANDOM_STATE, 
        stratify=y,
        shuffle=False     # Explicitly shuffle data
    )
    
    # Second split: Split temp into 50% validation, 50% test (20% and 20% of total)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, 
        test_size=0.50,  # 50% of 40% = 20% of total
        random_state=RANDOM_STATE, 
        stratify=y_temp,
        shuffle=False  # Explicitly shuffle data
    )
    
    print(f"Training set: {X_train.shape} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"Validation set: {X_val.shape} ({len(X_val)/len(X)*100:.1f}%)")
    print(f"Test set: {X_test.shape} ({len(X_test)/len(X)*100:.1f}%)")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def evaluate_model(model, X, y, set_name="Test"):
    """Evaluate a model and return metrics"""
    y_pred = model.predict(X)
    
    metrics = {
        'Accuracy': accuracy_score(y, y_pred),
        'Precision': precision_score(y, y_pred, zero_division=0),
        'Recall': recall_score(y, y_pred, zero_division=0),
        'F1-Score': f1_score(y, y_pred, zero_division=0)
    }
    
    return metrics, y_pred

def save_model(model, model_name, metrics, params=None, output_dir=OUTPUT_DIR):
    """Save model and its information"""
    # Save model
    model_path = f"{output_dir}/{model_name.lower().replace(' ', '_')}_model.pkl"
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")
    
    # Save model info
    info_path = f"{output_dir}/{model_name.lower().replace(' ', '_')}_info.txt"
    with open(info_path, 'w') as f:
        f.write(f"Model: {model_name}\n")
        f.write("="*50 + "\n\n")
        f.write("Test Performance:\n")
        for metric, value in metrics.items():
            f.write(f"  {metric}: {value:.4f}\n")
        
        if params:
            f.write("\n" + "="*50 + "\n")
            f.write("Best Hyperparameters:\n")
            for param, value in params.items():
                f.write(f"  {param}: {value}\n")
    
    print(f"Model info saved to {info_path}")

def create_confusion_matrix(model, X_test, y_test, model_name, output_dir=OUTPUT_DIR):
    """Create and save confusion matrix"""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Count'})
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    save_path = f"{output_dir}/{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

def create_roc_curve(model, X_test, y_test, model_name, output_dir=OUTPUT_DIR):
    """Create and save ROC curve"""
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        save_path = f"{output_dir}/{model_name.lower().replace(' ', '_')}_roc_curve.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"ROC curve saved to {save_path}")

def create_learning_curve(model, X, y, model_name, output_dir=OUTPUT_DIR):
    """Create and save learning curve"""
    # Create model copy without early stopping for learning curves
    if isinstance(model, xgb.XGBClassifier):
        params = model.get_params()
        params.pop('early_stopping_rounds', None)
        model_for_lc = xgb.XGBClassifier(**params)
    elif isinstance(model, GradientBoostingClassifier):
        params = model.get_params()
        params.pop('n_iter_no_change', None)
        params.pop('validation_fraction', None)
        model_for_lc = GradientBoostingClassifier(**params)
    else:
        model_for_lc = model
    
    try:
        train_sizes, train_scores, val_scores = learning_curve(
            model_for_lc, X, y,
            train_sizes=np.linspace(0.1, 1.0, 10),
            cv=3,
            scoring='f1',
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, label='Training Score', color='blue', linewidth=2)
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                         alpha=0.15, color='blue')
        plt.plot(train_sizes, val_mean, label='Validation Score', color='red', linewidth=2)
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                         alpha=0.15, color='red')
        
        plt.xlabel('Training Set Size', fontsize=12)
        plt.ylabel('F1 Score', fontsize=12)
        plt.title(f'Learning Curve - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc='best')
        plt.grid(alpha=0.3)
        
        # Check overfitting
        final_gap = train_mean[-1] - val_mean[-1]
        if final_gap > 0.1:
            status = f'⚠️ Possible Overfitting (Gap: {final_gap:.3f})'
            color = 'yellow'
        elif final_gap < -0.05:
            status = f'ℹ️ Underfitting (Gap: {final_gap:.3f})'
            color = 'lightblue'
        else:
            status = f'✓ Good Generalization (Gap: {final_gap:.3f})'
            color = 'lightgreen'
        
        plt.text(0.5, 0.02, status, transform=plt.gca().transAxes, fontsize=10,
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.5), ha='center')
        
        plt.tight_layout()
        save_path = f"{output_dir}/{model_name.lower().replace(' ', '_')}_learning_curve.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Learning curve saved to {save_path}")
    except Exception as e:
        print(f"Warning: Could not generate learning curve for {model_name}: {str(e)}")

def print_metrics(metrics, set_name="Test"):
    """Print evaluation metrics"""
    print(f"\n{set_name} Set Performance:")
    print("-" * 40)
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
