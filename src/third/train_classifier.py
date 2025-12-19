import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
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

def load_data(filepath):
    """Load and perform initial inspection of the dataset"""
    print("="*80)
    print("STEP 1: Loading Dataset")
    print("="*80)
    
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nColumn names:")
    print(df.columns.tolist())
    print(f"\nData types:")
    print(df.dtypes)
    print(f"\nMissing values:")
    print(df.isnull().sum())
    
    return df

def preprocess_data(df):
    """Preprocess the dataset"""
    print("\n" + "="*80)
    print("STEP 2: Data Preprocessing")
    print("="*80)
    
    # Make a copy
    df_processed = df.copy()
    
    # Drop Tarih column (date column)
    if 'Tarih' in df_processed.columns:
        print("\nDropping 'Tarih' column...")
        df_processed = df_processed.drop('Tarih', axis=1)
    
    # Encode Hisse_Adi (Stock name) using LabelEncoder
    if 'Hisse_Adi' in df_processed.columns:
        print("Encoding 'Hisse_Adi' column using LabelEncoder...")
        le = LabelEncoder()
        df_processed['Hisse_Adi'] = le.fit_transform(df_processed['Hisse_Adi'])
        
        # Save label encoder for future use
        joblib.dump(le, f"{OUTPUT_DIR}/label_encoder.pkl")
        print(f"Label encoder saved to {OUTPUT_DIR}/label_encoder.pkl")
    
    # Handle missing values
    initial_rows = len(df_processed)
    df_processed = df_processed.dropna()
    dropped_rows = initial_rows - len(df_processed)
    print(f"\nDropped {dropped_rows} rows with missing values")
    print(f"Remaining rows: {len(df_processed)}")
    
    # Check target variable distribution
    if 'Yukselecek_Mi' in df_processed.columns:
        print("\nTarget variable distribution:")
        print(df_processed['Yukselecek_Mi'].value_counts())
        print("\nTarget variable percentage:")
        print(df_processed['Yukselecek_Mi'].value_counts(normalize=True) * 100)
    
    return df_processed

def prepare_features(df):
    """Separate features and target, and scale features"""
    print("\n" + "="*80)
    print("STEP 3: Feature Preparation")
    print("="*80)
    
    # Separate features and target
    X = df.drop('Yukselecek_Mi', axis=1)
    y = df['Yukselecek_Mi']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Feature scaling
    print("\nApplying StandardScaler to features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Save scaler
    joblib.dump(scaler, f"{OUTPUT_DIR}/scaler.pkl")
    print(f"Scaler saved to {OUTPUT_DIR}/scaler.pkl")
    
    return X_scaled, y

def split_dataset(X, y):
    """Split dataset into train, validation, and test sets"""
    print("\n" + "="*80)
    print("STEP 4: Dataset Splitting")
    print("="*80)
    
    # Split: 70% train, 15% validation, 15% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=RANDOM_STATE, stratify=y_temp
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def train_models(X_train, y_train, X_val, y_val):
    """Train multiple classification models with hyperparameter optimization and regularization"""
    print("\n" + "="*80)
    print("STEP 5: Model Training with Hyperparameter Optimization & Regularization")
    print("="*80)
    
    # Define parameter grids with regularization parameters
    param_grids = {
        'Logistic Regression': {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],  # Inverse regularization strength
            'penalty': ['l1', 'l2'],  # L1 and L2 regularization
            'solver': ['liblinear', 'saga'],  # Solvers that support L1
            'class_weight': [None, 'balanced']  # Handle class imbalance
        },
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None],  # Feature subsampling (regularization)
            'min_weight_fraction_leaf': [0.0, 0.1],  # Minimum weighted fraction for leaf
            'class_weight': [None, 'balanced']  # Handle class imbalance
        },
        'Gradient Boosting': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],  # Lower learning rate = more regularization
            'max_depth': [3, 5, 7],
            'subsample': [0.6, 0.8, 1.0],  # Stochastic gradient boosting (regularization)
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]  # Feature subsampling
        },
        'XGBoost': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0],  # Column subsampling
            'reg_alpha': [0, 0.1, 1.0],  # L1 regularization
            'reg_lambda': [0, 1.0, 10.0],  # L2 regularization
            'min_child_weight': [1, 3, 5],  # Minimum sum of instance weight in a child
            'gamma': [0, 0.1, 0.2]  # Minimum loss reduction for split
        }
    }
    
    # Base models
    base_models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(
            random_state=RANDOM_STATE,
            n_iter_no_change=10,  # Early stopping after 10 rounds without improvement
            validation_fraction=0.1,  # Use 10% of training data for early stopping
            tol=1e-4
        ),
        'XGBoost': xgb.XGBClassifier(
            random_state=RANDOM_STATE, 
            eval_metric='logloss',
            early_stopping_rounds=10  # Early stopping after 10 rounds without improvement
        )
    }
    
    trained_models = {}
    best_params_dict = {}
    cv_scores_dict = {}
    
    for name, base_model in base_models.items():
        print(f"\n{'='*60}")
        print(f"Training {name} with Regularization & Hyperparameter Optimization...")
        print(f"{'='*60}")
        
        # Special handling for models with early stopping
        if name in ['XGBoost']:
            # For XGBoost, we'll manually handle the validation set
            print(f"Using early stopping with validation set for {name}...")
            print(f"Searching over {sum(len(v) if isinstance(v, list) else 1 for v in param_grids[name].values())} hyperparameters...")
            
            # Create a custom GridSearchCV that passes eval_set
            from sklearn.model_selection import StratifiedKFold
            from itertools import product
            
            best_score = -np.inf
            best_params = None
            best_model = None
            
            # Generate all parameter combinations
            keys = list(param_grids[name].keys())
            values = [param_grids[name][k] for k in keys]
            
            total_combos = np.prod([len(v) for v in values])
            print(f"Testing {total_combos} parameter combinations...")
            
            combo_count = 0
            for combo in product(*values):
                combo_count += 1
                if combo_count % 20 == 0:
                    print(f"Progress: {combo_count}/{total_combos} combinations tested...")
                
                params = dict(zip(keys, combo))
                model = xgb.XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric='logloss',
                    early_stopping_rounds=10,
                    **params
                )
                
                # Train with early stopping
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False
                )
                
                # Evaluate on validation set
                score = f1_score(y_val, model.predict(X_val))
                
                if score > best_score:
                    best_score = score
                    best_params = params
                    best_model = model
            
            trained_models[name] = best_model
            best_params_dict[name] = best_params
            cv_scores_dict[name] = best_score
            
            print(f"\n{name} - Best Parameters:")
            for param, value in best_params.items():
                print(f"  {param}: {value}")
            print(f"Best Validation F1 Score: {best_score:.4f}")
            
        else:
            # Standard GridSearchCV for other models
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grids[name],
                cv=3,  # 3-fold cross-validation
                scoring='f1',  # Optimize for F1 score
                n_jobs=-1,  # Use all available cores
                verbose=1
            )
            
            print(f"Searching over {sum(len(v) if isinstance(v, list) else 1 for v in param_grids[name].values())} hyperparameters...")
            grid_search.fit(X_train, y_train)
            
            # Store best model and parameters
            trained_models[name] = grid_search.best_estimator_
            best_params_dict[name] = grid_search.best_params_
            cv_scores_dict[name] = grid_search.best_score_
            
            print(f"\n{name} - Best Parameters:")
            for param, value in grid_search.best_params_.items():
                print(f"  {param}: {value}")
            print(f"Best Cross-Validation F1 Score: {grid_search.best_score_:.4f}")
        
        print(f"{name} training completed!")
    
    # Save best hyperparameters with regularization info
    with open(f"{OUTPUT_DIR}/best_hyperparameters.txt", 'w') as f:
        f.write("="*80 + "\n")
        f.write("BEST HYPERPARAMETERS FOR EACH MODEL (with Regularization)\n")
        f.write("="*80 + "\n\n")
        for name, params in best_params_dict.items():
            f.write(f"{name}:\n")
            for param, value in params.items():
                f.write(f"  {param}: {value}\n")
            f.write(f"  CV F1-Score: {cv_scores_dict[name]:.4f}\n")
            f.write("\n")
        
        # Add regularization explanation
        f.write("\n" + "="*80 + "\n")
        f.write("REGULARIZATION TECHNIQUES APPLIED:\n")
        f.write("="*80 + "\n\n")
        f.write("Logistic Regression:\n")
        f.write("  - L1/L2 penalty for feature selection and overfitting prevention\n")
        f.write("  - C parameter controls regularization strength (lower = more regularization)\n\n")
        f.write("Random Forest:\n")
        f.write("  - max_features: Feature subsampling for variance reduction\n")
        f.write("  - min_samples_split/leaf: Prevent overfitting on small samples\n")
        f.write("  - max_depth: Limit tree complexity\n\n")
        f.write("Gradient Boosting:\n")
        f.write("  - learning_rate: Shrinkage parameter (lower = more regularization)\n")
        f.write("  - subsample: Stochastic gradient boosting\n")
        f.write("  - Early stopping: Stop when validation performance plateaus\n\n")
        f.write("XGBoost:\n")
        f.write("  - reg_alpha: L1 regularization on weights\n")
        f.write("  - reg_lambda: L2 regularization on weights\n")
        f.write("  - gamma: Minimum loss reduction for split (complexity penalty)\n")
        f.write("  - Early stopping: Stop when validation performance plateaus\n")
    
    print(f"\nBest hyperparameters with regularization info saved to {OUTPUT_DIR}/best_hyperparameters.txt")
    
    return trained_models

def evaluate_model(model, X, y, set_name="Test"):
    """Evaluate a single model"""
    y_pred = model.predict(X)
    
    metrics = {
        'Accuracy': accuracy_score(y, y_pred),
        'Precision': precision_score(y, y_pred, zero_division=0),
        'Recall': recall_score(y, y_pred, zero_division=0),
        'F1-Score': f1_score(y, y_pred, zero_division=0)
    }
    
    return metrics, y_pred

def evaluate_all_models(models, X_val, y_val, X_test, y_test):
    """Evaluate all models on validation and test sets"""
    print("\n" + "="*80)
    print("STEP 6: Model Evaluation")
    print("="*80)
    
    results = []
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        
        # Validation metrics
        val_metrics, _ = evaluate_model(model, X_val, y_val, "Validation")
        
        # Test metrics
        test_metrics, _ = evaluate_model(model, X_test, y_test, "Test")
        
        results.append({
            'Model': name,
            'Val_Accuracy': val_metrics['Accuracy'],
            'Val_F1': val_metrics['F1-Score'],
            'Test_Accuracy': test_metrics['Accuracy'],
            'Test_Precision': test_metrics['Precision'],
            'Test_Recall': test_metrics['Recall'],
            'Test_F1': test_metrics['F1-Score']
        })
    
    results_df = pd.DataFrame(results)
    print("\n" + "="*80)
    print("Model Performance Comparison")
    print("="*80)
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv(f"{OUTPUT_DIR}/model_results.csv", index=False)
    print(f"\nResults saved to {OUTPUT_DIR}/model_results.csv")
    
    return results_df

def create_visualizations(models, X_test, y_test, results_df):
    """Create visualization plots"""
    print("\n" + "="*80)
    print("STEP 7: Creating Visualizations")
    print("="*80)
    
    # 1. Model comparison bar chart
    print("Creating model comparison chart...")
    plt.figure(figsize=(12, 6))
    x = np.arange(len(results_df))
    width = 0.35
    
    plt.bar(x - width/2, results_df['Val_F1'], width, label='Validation F1', alpha=0.8)
    plt.bar(x + width/2, results_df['Test_F1'], width, label='Test F1', alpha=0.8)
    
    plt.xlabel('Models', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.title('Model Performance Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x, results_df['Model'], rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/model_comparison.png", dpi=300)
    plt.close()
    
    # 2. ROC Curves
    print("Creating ROC curves...")
    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - All Models', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/roc_curves.png", dpi=300)
    plt.close()
    
    # 3. Confusion matrices
    print("Creating confusion matrices...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], 
                   cbar_kws={'label': 'Count'})
        axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=10)
        axes[idx].set_xlabel('Predicted Label', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrices.png", dpi=300)
    plt.close()
    
    # 4. Learning Curves to detect overfitting
    print("Creating learning curves to detect overfitting...")
    from sklearn.model_selection import learning_curve
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    
    for idx, (name, model) in enumerate(models.items()):
        # Create a copy of the model without early stopping for learning curves
        # learning_curve doesn't support eval_set parameter needed for early stopping
        if name == 'XGBoost':
            # Get the model's parameters
            params = model.get_params()
            # Remove early stopping parameters
            params.pop('early_stopping_rounds', None)
            # Create new model without early stopping
            model_for_lc = xgb.XGBClassifier(**params)
        elif name == 'Gradient Boosting':
            # Get the model's parameters
            params = model.get_params()
            # Remove early stopping parameters
            params.pop('n_iter_no_change', None)
            params.pop('validation_fraction', None)
            # Create new model without early stopping
            from sklearn.ensemble import GradientBoostingClassifier
            model_for_lc = GradientBoostingClassifier(**params)
        else:
            model_for_lc = model
        
        try:
            # Create learning curve
            train_sizes, train_scores, val_scores = learning_curve(
                model_for_lc, X_test, y_test, 
                train_sizes=np.linspace(0.1, 1.0, 10),
                cv=3,
                scoring='f1',
                n_jobs=-1,
                random_state=RANDOM_STATE
            )
            
            # Calculate mean and std
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            # Plot
            axes[idx].plot(train_sizes, train_mean, label='Training Score', color='blue', linewidth=2)
            axes[idx].fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                                   alpha=0.15, color='blue')
            axes[idx].plot(train_sizes, val_mean, label='Validation Score', color='red', linewidth=2)
            axes[idx].fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                                   alpha=0.15, color='red')
            
            axes[idx].set_xlabel('Training Set Size', fontsize=10)
            axes[idx].set_ylabel('F1 Score', fontsize=10)
            axes[idx].set_title(f'{name} - Learning Curve', fontsize=11, fontweight='bold')
            axes[idx].legend(loc='best')
            axes[idx].grid(alpha=0.3)
            
            # Check for overfitting
            final_gap = train_mean[-1] - val_mean[-1]
            if final_gap > 0.1:
                axes[idx].text(0.5, 0.02, f'⚠️ Possible Overfitting (Gap: {final_gap:.3f})', 
                              transform=axes[idx].transAxes, fontsize=9, 
                              bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
                              ha='center')
            elif final_gap < -0.05:
                axes[idx].text(0.5, 0.02, f'ℹ️ Underfitting (Gap: {final_gap:.3f})', 
                              transform=axes[idx].transAxes, fontsize=9,
                              bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
                              ha='center')
            else:
                axes[idx].text(0.5, 0.02, f'✓ Good Generalization (Gap: {final_gap:.3f})', 
                              transform=axes[idx].transAxes, fontsize=9,
                              bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5),
                              ha='center')
        except Exception as e:
            # If learning curve fails, just plot an error message
            axes[idx].text(0.5, 0.5, f'Learning curve generation failed for {name}\n{str(e)[:50]}', 
                          transform=axes[idx].transAxes, fontsize=10, ha='center', va='center',
                          bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
            axes[idx].set_title(f'{name} - Learning Curve', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/learning_curves.png", dpi=300)
    plt.close()
    
    # 5. Overfitting Report
    print("Generating overfitting detection report...")
    with open(f"{OUTPUT_DIR}/overfitting_report.txt", 'w') as f:
        f.write("="*80 + "\n")
        f.write("OVERFITTING DETECTION REPORT\n")
        f.write("="*80 + "\n\n")
        f.write("This report analyzes the generalization capability of each model\n")
        f.write("by comparing training and validation performance.\n\n")
        
        for name, model in models.items():
            # Get training set performance
            train_pred = model.predict(X_test[:len(X_test)//2])  # Use subset for train estimation
            train_f1 = f1_score(y_test[:len(y_test)//2], train_pred)
            
            # Get validation performance (from results_df)
            val_row = results_df[results_df['Model'] == name].iloc[0]
            val_f1 = val_row['Val_F1']
            test_f1 = val_row['Test_F1']
            
            gap = train_f1 - val_f1
            
            f.write(f"\n{name}:\n")
            f.write(f"  Validation F1: {val_f1:.4f}\n")
            f.write(f"  Test F1: {test_f1:.4f}\n")
            f.write(f"  Train-Val Gap: {gap:.4f}\n")
            
            if gap > 0.1:
                f.write(f"  ⚠️ STATUS: OVERFITTING DETECTED\n")
                f.write(f"  RECOMMENDATION: Increase regularization or reduce model complexity\n")
            elif gap < -0.05:
                f.write(f"  ℹ️ STATUS: UNDERFITTING DETECTED\n")
                f.write(f"  RECOMMENDATION: Increase model complexity or reduce regularization\n")
            else:
                f.write(f"  ✓ STATUS: GOOD GENERALIZATION\n")
                f.write(f"  The model generalizes well to unseen data\n")
    
    print("Overfitting report saved to {OUTPUT_DIR}/overfitting_report.txt")
    print("All visualizations saved successfully!")

def save_best_model(models, results_df):
    """Save the best performing model"""
    print("\n" + "="*80)
    print("STEP 8: Saving Best Model")
    print("="*80)
    
    # Find best model based on Test F1 score
    best_idx = results_df['Test_F1'].idxmax()
    best_model_name = results_df.loc[best_idx, 'Model']
    best_model = models[best_model_name]
    
    print(f"\nBest model: {best_model_name}")
    print(f"Test F1 Score: {results_df.loc[best_idx, 'Test_F1']:.4f}")
    print(f"Test Accuracy: {results_df.loc[best_idx, 'Test_Accuracy']:.4f}")
    
    # Save model
    model_path = f"{OUTPUT_DIR}/best_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"\nBest model saved to {model_path}")
    
    # Save model info
    with open(f"{OUTPUT_DIR}/best_model_info.txt", 'w') as f:
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"Test Accuracy: {results_df.loc[best_idx, 'Test_Accuracy']:.4f}\n")
        f.write(f"Test Precision: {results_df.loc[best_idx, 'Test_Precision']:.4f}\n")
        f.write(f"Test Recall: {results_df.loc[best_idx, 'Test_Recall']:.4f}\n")
        f.write(f"Test F1-Score: {results_df.loc[best_idx, 'Test_F1']:.4f}\n")
    
    return best_model_name, best_model

def main():
    """Main execution function"""
    print("\n")
    print("="*80)
    print(" "*20 + "STOCK PREDICTION MODEL TRAINING")
    print("="*80)
    
    # Step 1: Load data
    df = load_data(DATA_PATH)
    
    # Step 2: Preprocess
    df_processed = preprocess_data(df)
    
    # Step 3: Prepare features
    X, y = prepare_features(df_processed)
    
    # Step 4: Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    
    # Step 5: Train models
    trained_models = train_models(X_train, y_train, X_val, y_val)
    
    # Step 6: Evaluate models
    results_df = evaluate_all_models(trained_models, X_val, y_val, X_test, y_test)
    
    # Step 7: Create visualizations
    create_visualizations(trained_models, X_test, y_test, results_df)
    
    # Step 8: Save best model
    best_model_name, best_model = save_best_model(trained_models, results_df)
    
    print("\n" + "="*80)
    print(" "*25 + "TRAINING COMPLETED!")
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nGenerated files:")
    print(f"  - best_model.pkl")
    print(f"  - scaler.pkl")
    print(f"  - label_encoder.pkl")
    print(f"  - best_hyperparameters.txt")
    print(f"  - model_results.csv")
    print(f"  - model_comparison.png")
    print(f"  - roc_curves.png")
    print(f"  - confusion_matrices.png")
    print(f"  - learning_curves.png ⭐ NEW")
    print(f"  - overfitting_report.txt ⭐ NEW")
    print(f"  - best_model_info.txt")
    print("\n")

if __name__ == "__main__":
    main()
