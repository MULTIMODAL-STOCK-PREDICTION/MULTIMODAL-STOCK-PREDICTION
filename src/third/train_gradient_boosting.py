"""
Train Gradient Boosting Model with Hyperparameter Optimization
Run: python src/third/train_gradient_boosting.py
"""

from utils import *
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier

def train_gradient_boosting(X_train, y_train, X_val, y_val):
    """Train Gradient Boosting with hyperparameter optimization"""
    print("\n" + "="*80)
    print("Training Gradient Boosting with Hyperparameter Optimization")
    print("="*80)
    
    # Parameter grid with regularization
    param_grid = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'subsample': [0.6, 0.8, 1.0],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None]
    }
    
    # Base model with early stopping
    base_model = GradientBoostingClassifier(
        random_state=RANDOM_STATE,
        n_iter_no_change=10,
        validation_fraction=0.1,
        tol=1e-4
    )
    
    # Grid search
    print(f"\nSearching through parameter space with early stopping...")
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    # Best model
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    print(f"\nBest Parameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    print(f"Best CV F1 Score: {best_score:.4f}")
    
    return best_model, best_params

def main():
    print("\n" + "="*80)
    print("GRADIENT BOOSTING MODEL TRAINING")
    print("="*80)
    
    # Load and preprocess data
    df = load_data()
    df_processed = preprocess_data(df)
    X, y = prepare_features(df_processed)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    
    # Train model
    model, params = train_gradient_boosting(X_train, y_train, X_val, y_val)
    
    # Evaluate
    print("\n" + "="*80)
    print("Model Evaluation")
    print("="*80)
    
    val_metrics, _ = evaluate_model(model, X_val, y_val, "Validation")
    print_metrics(val_metrics, "Validation")
    
    test_metrics, _ = evaluate_model(model, X_test, y_test, "Test")
    print_metrics(test_metrics, "Test")
    
    # Save model
    save_model(model, "Gradient Boosting", test_metrics, params)
    
    # Create visualizations
    print("\n" + "="*80)
    print("Creating Visualizations")
    print("="*80)
    
    create_confusion_matrix(model, X_test, y_test, "Gradient Boosting")
    create_roc_curve(model, X_test, y_test, "Gradient Boosting")
    create_learning_curve(model, X_test, y_test, "Gradient Boosting")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
