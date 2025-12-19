from utils import *
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin

class ThresholdLogisticRegression(BaseEstimator, ClassifierMixin):
    """Logistic Regression with optimized decision threshold"""
    
    def __init__(self, base_model=None, threshold=0.5):
        self.base_model = base_model
        self.threshold = threshold
    
    def fit(self, X, y):
        if self.base_model is None:
            self.base_model = LogisticRegression()
        self.base_model.fit(X, y)
        return self
    
    def predict_proba(self, X):
        return self.base_model.predict_proba(X)
    
    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)
    
    def get_params(self, deep=True):
        if self.base_model is None:
            return {'base_model': None, 'threshold': self.threshold}
        params = {'threshold': self.threshold}
        if deep:
            base_params = self.base_model.get_params(deep=True)
            for key, value in base_params.items():
                params[f'base_model__{key}'] = value
        return params
    
    def set_params(self, **params):
        threshold = params.pop('threshold', None)
        if threshold is not None:
            self.threshold = threshold
        
        base_params = {}
        for key, value in list(params.items()):
            if key.startswith('base_model__'):
                base_params[key.replace('base_model__', '')] = value
                params.pop(key)
        
        if base_params and self.base_model is not None:
            self.base_model.set_params(**base_params)
        
        return self

def train_logistic_regression(X_train, y_train, X_val, y_val):
    """Train Logistic Regression with hyperparameter optimization and threshold tuning"""
    print("\n" + "="*80)
    print("Training Logistic Regression with Hyperparameter Optimization")
    print("="*80)
    
    # Expanded parameter grid with less aggressive regularization
    # Always use balanced class weights to handle imbalance
    param_grid = {
        'C': [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100],  # Less regularization (higher C)
        'penalty': ['l1', 'l2'],  # Try both penalties
        'solver': ['liblinear', 'saga'],  # Solvers that work with L1 and L2
        'class_weight': ['balanced'],  # Force balanced - critical for imbalanced data
        'max_iter': [10000]  # Increased for better convergence
    }
    
    # Base model with less regularization
    base_model = LogisticRegression(
        max_iter=10000,
        random_state=RANDOM_STATE,
        tol=1e-4,
        warm_start=False,
        class_weight='balanced'  # Always use balanced as default
    )
    
    # Grid search
    print(f"\nSearching through {np.prod([len(v) for v in param_grid.values()])} parameter combinations...")
    print("Using BALANCED class weights to handle class imbalance")
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    # Best base model
    best_base_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    print(f"\nBest Parameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    print(f"Best CV F1 Score: {best_score:.4f}")
    
    # Diagnose probability distribution
    print("\n" + "="*80)
    print("Diagnosing Probability Distribution")
    print("="*80)
    
    y_train_proba = best_base_model.predict_proba(X_train)[:, 1]
    y_val_proba = best_base_model.predict_proba(X_val)[:, 1]
    
    print(f"Training probabilities - Mean: {y_train_proba.mean():.3f}, Std: {y_train_proba.std():.3f}")
    print(f"Training probabilities - Min: {y_train_proba.min():.3f}, Max: {y_train_proba.max():.3f}")
    print(f"Validation probabilities - Mean: {y_val_proba.mean():.3f}, Std: {y_val_proba.std():.3f}")
    print(f"Validation probabilities - Min: {y_val_proba.min():.3f}, Max: {y_val_proba.max():.3f}")
    
    # Check for bias
    if y_val_proba.min() > 0.3:
        print("⚠ WARNING: All probabilities > 0.3 - Model is biased toward class 1!")
    elif y_val_proba.max() < 0.7:
        print("⚠ WARNING: All probabilities < 0.7 - Model is biased toward class 0!")
    
    # Optimize threshold
    print("\n" + "="*80)
    print("Optimizing Decision Threshold")
    print("="*80)
    
    best_threshold = 0.5
    best_f1 = 0
    threshold_results = []
    
    for threshold in np.arange(0.1, 0.9, 0.05):
        y_val_pred = (y_val_proba >= threshold).astype(int)
        f1 = f1_score(y_val, y_val_pred)
        precision = precision_score(y_val, y_val_pred, zero_division=0)
        recall = recall_score(y_val, y_val_pred, zero_division=0)
        
        threshold_results.append({
            'threshold': threshold,
            'f1': f1,
            'precision': precision,
            'recall': recall
        })
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"\nOptimal threshold: {best_threshold:.3f}")
    print(f"F1 Score at optimal threshold: {best_f1:.4f}")
    
    # Show best few thresholds
    threshold_results_sorted = sorted(threshold_results, key=lambda x: x['f1'], reverse=True)[:5]
    print("\nTop 5 thresholds:")
    for tr in threshold_results_sorted:
        print(f"  Threshold: {tr['threshold']:.2f} - F1: {tr['f1']:.4f}, Precision: {tr['precision']:.4f}, Recall: {tr['recall']:.4f}")
    
    # Create wrapper with optimal threshold
    final_model = ThresholdLogisticRegression(
        base_model=best_base_model,
        threshold=best_threshold
    )
    
    return final_model, best_params

def main():
    print("\n" + "="*80)
    print("LOGISTIC REGRESSION MODEL TRAINING")
    print("="*80)
    
    # Load and preprocess data
    df = load_data()
    df_processed = preprocess_data(df)
    X, y = prepare_features(df_processed)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    
    # Train model
    model, params = train_logistic_regression(X_train, y_train, X_val, y_val)
    
    # Evaluate
    print("\n" + "="*80)
    print("Model Evaluation")
    print("="*80)
    
    val_metrics, _ = evaluate_model(model, X_val, y_val, "Validation")
    print_metrics(val_metrics, "Validation")
    
    test_metrics, _ = evaluate_model(model, X_test, y_test, "Test")
    print_metrics(test_metrics, "Test")
    
    # Save model
    save_model(model, "Logistic Regression", test_metrics, params)
    
    # Create visualizations
    print("\n" + "="*80)
    print("Creating Visualizations")
    print("="*80)
    
    create_confusion_matrix(model, X_test, y_test, "Logistic Regression")
    create_roc_curve(model, X_test, y_test, "Logistic Regression")
    create_learning_curve(model, X_test, y_test, "Logistic Regression")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
