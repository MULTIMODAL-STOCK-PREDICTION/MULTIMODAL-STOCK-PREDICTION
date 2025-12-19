"""
Train LSTM (Long Short-Term Memory) Neural Network Model
Deep learning approach for sequence-based stock prediction
Run: python src/third/train_lstm.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Import shared utilities
from utils import (
    DATA_PATH, OUTPUT_DIR, RANDOM_STATE,
    load_data, preprocess_data, prepare_features, split_dataset,
    create_confusion_matrix, create_roc_curve, print_metrics
)

# Set random seeds for reproducibility
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# Configure GPU
print("\n" + "="*80)
print("GPU Configuration")
print("="*80)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Enable memory growth to prevent TensorFlow from allocating all GPU memory
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        
        # Set the visible GPU devices
        tf.config.set_visible_devices(gpus, 'GPU')
        
        print(f"✓ Found {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
        print("✓ GPU memory growth enabled")
        print("✓ TensorFlow will use discrete GPU")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")
else:
    print("⚠ No GPU found. Training will use CPU (slower)")
    print("  To use GPU, ensure you have:")
    print("  - CUDA-compatible GPU")
    print("  - CUDA Toolkit installed")
    print("  - cuDNN installed")
    print("  - tensorflow-gpu or tensorflow>=2.0 installed")

# Log device placement
tf.debugging.set_log_device_placement(False)  # Set to True for debugging

def create_sequences(X, y, sequence_length=10):
    """
    Create sequences for LSTM input
    Uses past N timesteps to predict current timestep
    """
    print(f"\nCreating sequences with length {sequence_length}...")
    
    X_seq = []
    y_seq = []
    
    for i in range(sequence_length, len(X)):
        X_seq.append(X.iloc[i-sequence_length:i].values)
        y_seq.append(y.iloc[i])
    
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    
    print(f"Sequence data shape: {X_seq.shape}")
    print(f"Original samples: {len(X)} -> Sequence samples: {len(X_seq)}")
    
    return X_seq, y_seq

def build_lstm_model(input_shape, units=64, dropout=0.3, l2_reg=0.001, learning_rate=0.001):
    """Build LSTM model with regularization"""
    model = Sequential([
        # First LSTM layer with return sequences
        LSTM(units, return_sequences=True, input_shape=input_shape,
             kernel_regularizer=l2(l2_reg),
             recurrent_regularizer=l2(l2_reg)),
        BatchNormalization(),
        Dropout(dropout),
        
        # Second LSTM layer
        LSTM(units // 2, return_sequences=False,
             kernel_regularizer=l2(l2_reg),
             recurrent_regularizer=l2(l2_reg)),
        BatchNormalization(),
        Dropout(dropout),
        
        # Dense layers
        Dense(32, activation='relu', kernel_regularizer=l2(l2_reg)),
        Dropout(dropout / 2),
        
        # Output layer
        Dense(1, activation='sigmoid')
    ])
    
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model

def train_lstm(X_train, y_train, X_val, y_val, sequence_length=10):
    """Train LSTM with hyperparameter tuning"""
    print("\n" + "="*80)
    print("Training LSTM with Hyperparameter Optimization")
    print("="*80)
    
    # Create sequences
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, sequence_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, sequence_length)
    
    # Hyperparameter grid (simplified for LSTM due to training time)
    param_grid = {
        'units': [32, 64, 128],
        'dropout': [0.2, 0.3, 0.4],
        'l2_reg': [0.0001, 0.001, 0.01],
        'learning_rate': [0.0001, 0.001, 0.01],
        'batch_size': [32, 64]
    }
    
    print(f"\nTesting combinations of hyperparameters...")
    print("This may take a while for deep learning models...")
    
    best_val_f1 = 0
    best_params = None
    best_model = None
    best_history = None
    
    # Manual grid search (simplified - testing key combinations)
    configs = [
        {'units': 64, 'dropout': 0.3, 'l2_reg': 0.001, 'learning_rate': 0.001, 'batch_size': 32},
        {'units': 128, 'dropout': 0.3, 'l2_reg': 0.01, 'learning_rate': 0.001, 'batch_size': 32},
        {'units': 64, 'dropout': 0.4, 'l2_reg': 0.001, 'learning_rate': 0.0001, 'batch_size': 64},
    ]
    
    for idx, params in enumerate(configs, 1):
        print(f"\n[{idx}/{len(configs)}] Testing configuration:")
        for k, v in params.items():
            print(f"  {k}: {v}")
        
        # Build model
        model = build_lstm_model(
            input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]),
            units=params['units'],
            dropout=params['dropout'],
            l2_reg=params['l2_reg'],
            learning_rate=params['learning_rate']
        )
        
        # Callbacks
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=0
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=0
        )
        
        # Train
        history = model.fit(
            X_train_seq, y_train_seq,
            validation_data=(X_val_seq, y_val_seq),
            epochs=50,
            batch_size=params['batch_size'],
            callbacks=[early_stop, reduce_lr],
            verbose=0
        )
        
        # Evaluate
        y_pred_prob = model.predict(X_val_seq, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        val_f1 = f1_score(y_val_seq, y_pred)
        
        print(f"  Validation F1: {val_f1:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_params = params
            best_model = model
            best_history = history
    
    print(f"\nBest Configuration:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print(f"Best Validation F1: {best_val_f1:.4f}")
    
    return best_model, best_params, best_history, sequence_length

def evaluate_lstm(model, X, y, sequence_length, set_name="Test"):
    """Evaluate LSTM model"""
    X_seq, y_seq = create_sequences(X, y, sequence_length)
    
    y_pred_prob = model.predict(X_seq, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    metrics = {
        'Accuracy': accuracy_score(y_seq, y_pred),
        'Precision': precision_score(y_seq, y_pred, zero_division=0),
        'Recall': recall_score(y_seq, y_pred, zero_division=0),
        'F1-Score': f1_score(y_seq, y_pred, zero_division=0)
    }
    
    return metrics, y_seq, y_pred

def plot_training_history(history, output_dir=OUTPUT_DIR):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/lstm_training_history.png", dpi=300)
    plt.close()
    print(f"Training history saved to {output_dir}/lstm_training_history.png")

def save_lstm_model(model, params, metrics, sequence_length, output_dir=OUTPUT_DIR):
    """Save LSTM model and info"""
    # Save model
    model_path = f"{output_dir}/lstm_model.h5"
    model.save(model_path)
    print(f"\nModel saved to {model_path}")
    
    # Save sequence length
    joblib.dump(sequence_length, f"{output_dir}/lstm_sequence_length.pkl")
    
    # Save info
    with open(f"{output_dir}/lstm_info.txt", 'w') as f:
        f.write("Model: LSTM (Long Short-Term Memory)\n")
        f.write("="*50 + "\n\n")
        f.write("Test Performance:\n")
        for metric, value in metrics.items():
            f.write(f"  {metric}: {value:.4f}\n")
        
        f.write("\n" + "="*50 + "\n")
        f.write("Best Hyperparameters:\n")
        for param, value in params.items():
            f.write(f"  {param}: {value}\n")
        f.write(f"  sequence_length: {sequence_length}\n")
        
        f.write("\n" + "="*50 + "\n")
        f.write("Model Architecture:\n")
        model.summary(print_fn=lambda x: f.write(x + '\n'))
    
    print(f"Model info saved to {output_dir}/lstm_info.txt")

def main():
    print("\n" + "="*80)
    print("LSTM MODEL TRAINING")
    print("="*80)
    
    # Load and preprocess data
    df = load_data()
    df_processed = preprocess_data(df)
    X, y = prepare_features(df_processed)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    
    # Train model
    model, params, history, seq_len = train_lstm(X_train, y_train, X_val, y_val)
    
    # Evaluate
    print("\n" + "="*80)
    print("Model Evaluation")
    print("="*80)
    
    val_metrics, _, _ = evaluate_lstm(model, X_val, y_val, seq_len, "Validation")
    print_metrics(val_metrics, "Validation")
    
    test_metrics, y_test_seq, y_pred = evaluate_lstm(model, X_test, y_test, seq_len, "Test")
    print_metrics(test_metrics, "Test")
    
    # Save model
    save_lstm_model(model, params, test_metrics, seq_len)
    
    # Create visualizations
    print("\n" + "="*80)
    print("Creating Visualizations")
    print("="*80)
    
    plot_training_history(history)
    
    # Confusion matrix
    cm = confusion_matrix(y_test_seq, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - LSTM', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/lstm_confusion_matrix.png", dpi=300)
    plt.close()
    print(f"Confusion matrix saved to {OUTPUT_DIR}/lstm_confusion_matrix.png")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nNOTE: To use this model for prediction:")
    print("  1. Load model: keras.models.load_model('lstm_model.h5')")
    print("  2. Load sequence_length: joblib.load('lstm_sequence_length.pkl')")
    print("  3. Create sequences from your data")
    print("  4. Predict: model.predict(sequences)")

if __name__ == "__main__":
    main()
