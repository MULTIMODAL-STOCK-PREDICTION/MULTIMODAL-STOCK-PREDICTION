"""
Train XGBoost Model with Hyperparameter Optimization
Run: python src/third/train_xgboost.py
"""

from utils import *
import xgboost as xgb
from itertools import product
from sklearn.metrics import f1_score

# Configure GPU for XGBoost
print("\n" + "="*80)
print("GPU Configuration for XGBoost")
print("="*80)

# Check if GPU is available
try:
    # Try to detect CUDA-capable GPU
    import subprocess
    result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
    gpu_available = result.returncode == 0
    
    if gpu_available:
        print("✓ NVIDIA GPU detected")
        print("✓ XGBoost will use GPU acceleration (device='cuda:0')")
        USE_GPU = True
        # Parse GPU info
        if 'NVIDIA' in result.stdout:
            gpu_info = [line for line in result.stdout.split('\n') if 'NVIDIA' in line and '|' in line]
            if gpu_info:
                print(f"  GPU Info: {gpu_info[0].split('|')[1].strip()}")
    else:
        print("⚠ No NVIDIA GPU detected")
        print("  XGBoost will use CPU (tree_method='hist')")
        USE_GPU = False
except Exception as e:
    print("⚠ Could not detect GPU, using CPU")
    print(f"  Reason: {str(e)}")
    USE_GPU = False

if USE_GPU:
    print("\n💡 GPU Training Tips:")
    print("  - GPU training is 5-10x faster than CPU")
    print("  - Ensure CUDA toolkit is installed")
    print("  - XGBoost should be compiled with GPU support")
else:
    print("\n💡 To enable GPU acceleration:")
    print("  - Install CUDA toolkit")
    print("  - Install XGBoost with GPU support: pip install xgboost[gpu]")
    print("  - Ensure you have an NVIDIA GPU")

def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost with hyperparameter optimization and early stopping"""
    print("\n" + "="*80)
    print("Training XGBoost with Hyperparameter Optimization & Early Stopping")
    print("="*80)
    
    # Parameter grid with regularization
    param_grid = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'reg_alpha': [0, 0.1, 1.0],
        'reg_lambda': [0, 1.0, 10.0],
        'min_child_weight': [1, 3, 5],
        'gamma': [0, 0.1, 0.2]
    }
    
    # Manual grid search with early stopping (GridSearchCV doesn't support eval_set)
    print(f"\nUsing validation-based early stopping...")
    
    best_score = -np.inf
    best_params = None
    best_model = None
    
    # Generate all combinations
    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    
    total_combos = np.prod([len(v) for v in values])
    print(f"Testing {total_combos} parameter combinations...")
    
    combo_count = 0
    for combo in product(*values):
        combo_count += 1
        if combo_count % 50 == 0:
            print(f"Progress: {combo_count}/{total_combos} combinations tested...")
        
        params = dict(zip(keys, combo))
        
        # Configure for GPU or CPU
        if USE_GPU:
            model = xgb.XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric='logloss',
                early_stopping_rounds=10,
                tree_method='hist',  # Modern XGBoost uses 'hist' with device parameter
                device='cuda:0',  # GPU device (XGBoost 3.1+)
                **params
            )
        else:
            model = xgb.XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric='logloss',
                early_stopping_rounds=10,
                tree_method='hist',  # CPU histogram method
                **params
            )
        
        # Train with early stopping
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        # Evaluate
        score = f1_score(y_val, model.predict(X_val))
        
        if score > best_score:
            best_score = score
            best_params = params
            best_model = model
    
    print(f"\n{combo_count}/{total_combos} combinations tested")
    print(f"\nBest Parameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    print(f"Best Validation F1 Score: {best_score:.4f}")
    
    return best_model, best_params

def main():
    print("\n" + "="*80)
    print("XGBOOST MODEL TRAINING")
    print("="*80)
    
    # Load and preprocess data
    df = load_data()
    df_processed = preprocess_data(df)
    X, y = prepare_features(df_processed)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    
    # Train model
    model, params = train_xgboost(X_train, y_train, X_val, y_val)
    
    # Evaluate
    print("\n" + "="*80)
    print("Model Evaluation")
    print("="*80)
    
    val_metrics, _ = evaluate_model(model, X_val, y_val, "Validation")
    print_metrics(val_metrics, "Validation")
    
    test_metrics, _ = evaluate_model(model, X_test, y_test, "Test")
    print_metrics(test_metrics, "Test")
    
    # Save model
    save_model(model, "XGBoost", test_metrics, params)
    
    # Create visualizations
    print("\n" + "="*80)
    print("Creating Visualizations")
    print("="*80)
    
    create_confusion_matrix(model, X_test, y_test, "XGBoost")
    create_roc_curve(model, X_test, y_test, "XGBoost")
    create_learning_curve(model, X_test, y_test, "XGBoost")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
