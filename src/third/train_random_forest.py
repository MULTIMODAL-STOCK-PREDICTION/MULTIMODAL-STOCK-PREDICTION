"""
Train Random Forest Model with Hyperparameter Optimization
Run: python src/third/train_random_forest.py
"""

from utils import *
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

def train_random_forest(X_train, y_train, X_val, y_val):
    """Train Random Forest with hyperparameter optimization"""
    print("\n" + "="*80)
    print("Training Random Forest with Hyperparameter Optimization")
    print("="*80)
    
    # Parameter grid with regularization
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None],
        'min_weight_fraction_leaf': [0.0, 0.1],
        'class_weight': [None, 'balanced']
    }
    
    # Base model
    base_model = RandomForestClassifier(random_state=RANDOM_STATE)
    
    # Grid search
    print(f"\nSearching through parameter space...")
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
    
    # Feature importance
    print("\n" + "="*80)
    print("Top 10 Feature Importances")
    print("="*80)
    importances = best_model.feature_importances_
    feature_names = X_train.columns
    indices = np.argsort(importances)[::-1][:10]
    
    for i, idx in enumerate(indices, 1):
        print(f"{i}. {feature_names[idx]}: {importances[idx]:.4f}")
    
    return best_model, best_params

def main():
    print("\n" + "="*80)
    print("RANDOM FOREST MODEL TRAINING")
    print("="*80)
    
    # Load and preprocess data
    df = load_data()
    df_processed = preprocess_data(df)
    X, y = prepare_features(df_processed)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    
    # Train model
    model, params = train_random_forest(X_train, y_train, X_val, y_val)
    
    # Evaluate
    print("\n" + "="*80)
    print("Model Evaluation")
    print("="*80)
    
    val_metrics, _ = evaluate_model(model, X_val, y_val, "Validation")
    print_metrics(val_metrics, "Validation")
    
    test_metrics, _ = evaluate_model(model, X_test, y_test, "Test")
    print_metrics(test_metrics, "Test")
    
    # Save model
    save_model(model, "Random Forest", test_metrics, params)
    
    # Create visualizations
    print("\n" + "="*80)
    print("Creating Visualizations")
    print("="*80)
    
    create_confusion_matrix(model, X_test, y_test, "Random Forest")
    create_roc_curve(model, X_test, y_test, "Random Forest")
    create_learning_curve(model, X_test, y_test, "Random Forest")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
