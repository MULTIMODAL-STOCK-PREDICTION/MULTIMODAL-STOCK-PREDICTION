"""
Train and Compare All Models
This script trains all models and compares their performance
Run: python src/third/train_all_models.py
"""

from utils import *
from train_logistic_regression import train_logistic_regression
from train_random_forest import train_random_forest
from train_gradient_boosting import train_gradient_boosting
from train_xgboost import train_xgboost
from train_lstm import train_lstm, evaluate_lstm
import os

# Configure GPU for TensorFlow (if LSTM is being used)
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

def compare_models(models_dict, X_val, y_val, X_test, y_test, lstm_seq_len=None):
    """Compare all models and create comparison visualizations"""
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    
    results = []
    
    for name, model in models_dict.items():
        # Special handling for LSTM
        if name == 'LSTM' and lstm_seq_len:
            val_metrics, _, _ = evaluate_lstm(model, X_val, y_val, lstm_seq_len)
            test_metrics, _, _ = evaluate_lstm(model, X_test, y_test, lstm_seq_len)
        else:
            val_metrics, _ = evaluate_model(model, X_val, y_val)
            test_metrics, _ = evaluate_model(model, X_test, y_test)
        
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
    print("\n")
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv(f"{OUTPUT_DIR}/all_models_comparison.csv", index=False)
    print(f"\nComparison saved to {OUTPUT_DIR}/all_models_comparison.csv")
    
    return results_df

def create_comparison_visualizations(models_dict, results_df, X_test, y_test, lstm_seq_len=None):
    """Create comprehensive comparison visualizations"""
    print("\n" + "="*80)
    print("CREATING COMPARISON VISUALIZATIONS")
    print("="*80)
    
    # 1. Model comparison bar chart
    print("Creating model comparison chart...")
    plt.figure(figsize=(14, 6))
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
    plt.savefig(f"{OUTPUT_DIR}/all_models_comparison.png", dpi=300)
    plt.close()
    
    # 2. ROC Curves
    print("Creating combined ROC curves...")
    plt.figure(figsize=(10, 8))
    
    for name, model in models_dict.items():
        if name == 'LSTM' and lstm_seq_len:
            # LSTM needs sequence data
            from train_lstm import create_sequences
            X_test_seq, y_test_seq = create_sequences(X_test, y_test, lstm_seq_len)
            y_proba = model.predict(X_test_seq, verbose=0).flatten()
            fpr, tpr, _ = roc_curve(y_test_seq, y_proba)
        elif hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
        else:
            continue
        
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
    plt.savefig(f"{OUTPUT_DIR}/all_models_roc_curves.png", dpi=300)
    plt.close()
    
    # 3. Confusion matrices grid (updated for 5 models)
    print("Creating confusion matrices grid...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for idx, (name, model) in enumerate(models_dict.items()):
        if name == 'LSTM' and lstm_seq_len:
            from train_lstm import create_sequences
            X_test_seq, y_test_seq = create_sequences(X_test, y_test, lstm_seq_len)
            y_pred_prob = model.predict(X_test_seq, verbose=0)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            cm = confusion_matrix(y_test_seq, y_pred)
        else:
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   cbar_kws={'label': 'Count'})
        axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=10)
        axes[idx].set_xlabel('Predicted Label', fontsize=10)
    
    # Hide the extra subplot
    if len(models_dict) < 6:
        axes[5].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/all_models_confusion_matrices.png", dpi=300)
    plt.close()
    
    print("All comparison visualizations created!")

def save_best_model(models_dict, results_df):
    """Find and mark the best model"""
    best_idx = results_df['Test_F1'].idxmax()
    best_model_name = results_df.loc[best_idx, 'Model']
    
    print("\n" + "="*80)
    print("BEST MODEL")
    print("="*80)
    print(f"\nBest model: {best_model_name}")
    print(f"Test F1 Score: {results_df.loc[best_idx, 'Test_F1']:.4f}")
    print(f"Test Accuracy: {results_df.loc[best_idx, 'Test_Accuracy']:.4f}")
    
    return best_model_name

def main():
    print("\n" + "="*80)
    print("TRAIN AND COMPARE ALL MODELS")
    print("="*80)
    
    # Load and preprocess data
    print("\nLoading data...")
    df = load_data()
    df_processed = preprocess_data(df)
    X, y = prepare_features(df_processed)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    
    # Train all models
    models = {}
    lstm_seq_len = None
    
    print("\n" + "="*80)
    print("TRAINING ALL MODELS (ML + Deep Learning)")
    print("="*80)
    
    print("\n[1/5] Training Logistic Regression...")
    lr_model, _ = train_logistic_regression(X_train, y_train, X_val, y_val)
    models['Logistic Regression'] = lr_model
    
    print("\n[2/5] Training Random Forest...")
    rf_model, _ = train_random_forest(X_train, y_train, X_val, y_val)
    models['Random Forest'] = rf_model
    
    print("\n[3/5] Training Gradient Boosting...")
    gb_model, _ = train_gradient_boosting(X_train, y_train, X_val, y_val)
    models['Gradient Boosting'] = gb_model
    
    print("\n[4/5] Training XGBoost...")
    xgb_model, _ = train_xgboost(X_train, y_train, X_val, y_val)
    models['XGBoost'] = xgb_model
    
    print("\n[5/5] Training LSTM (Deep Learning)...")
    lstm_model, _, _, lstm_seq_len = train_lstm(X_train, y_train, X_val, y_val)
    models['LSTM'] = lstm_model
    
    # Compare models
    results_df = compare_models(models, X_val, y_val, X_test, y_test, lstm_seq_len)
    
    # Create comparison visualizations
    create_comparison_visualizations(models, results_df, X_test, y_test, lstm_seq_len)
    
    # Identify best model
    best_model_name = save_best_model(models, results_df)
    
    print("\n" + "="*80)
    print("ALL TRAINING AND COMPARISON COMPLETED!")
    print("="*80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("\nGenerated comparison files:")
    print("  - all_models_comparison.csv")
    print("  - all_models_comparison.png")
    print("  - all_models_roc_curves.png")
    print("  - all_models_confusion_matrices.png")
    print("\nPlus individual model files for each trained model.")
    print("\n")

if __name__ == "__main__":
    main()
