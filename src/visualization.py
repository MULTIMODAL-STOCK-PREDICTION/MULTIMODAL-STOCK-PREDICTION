import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

def plot_model_comparison(results, save_path="results/model_comparison.png"):
    """
    Plot comparison of model metrics.
    results: dict like {'ModelName': {'Accuracy': 0.8, 'F1 Score': 0.7}, ...}
    """
    df_results = pd.DataFrame(results).T
    df_results.plot(kind='bar', figsize=(10, 6))
    plt.title('Model Comparison')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved model comparison plot to {save_path}")
    plt.close()

def plot_feature_importance(model, feature_names, save_path="results/feature_importance.png"):
    """
    Plot feature importance for tree-based models.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(12, 6))
        plt.title("Feature Importance")
        plt.bar(range(len(importances)), importances[indices], align="center")
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Saved feature importance plot to {save_path}")
        plt.close()

def plot_predictions(y_true, y_pred, title="Confusion Matrix", save_path="results/confusion_matrix.png"):
    """
    Plot Confusion Matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved prediction plot to {save_path}")
    plt.close()

def plot_training_history(histories, save_path="results/training_history.png"):
    """
    Plot accuracy vs epochs for multiple models.
    histories: dict like {'ModelName': [acc_epoch_1, acc_epoch_2, ...]}
    """
    plt.figure(figsize=(10, 6))
    
    for model_name, history in histories.items():
        plt.plot(history, label=model_name)
        
    plt.title('Model Accuracy vs Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved training history plot to {save_path}")
    plt.close()

def plot_train_test_history(histories, save_path="results/train_test_history.png"):
    """
    Plot Train vs Test Accuracy over epochs for each model.
    histories: dict like {'ModelName': {'train': [...], 'test': [...]}, ...}
    """
    # Create subplots, one for each model
    n_models = len(histories)
    cols = 2
    rows = (n_models + 1) // 2
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten()
    
    for i, (model_name, history) in enumerate(histories.items()):
        ax = axes[i]
        ax.plot(history['train'], label='Train Accuracy')
        ax.plot(history['test'], label='Test Accuracy')
        ax.set_title(f'{model_name} Accuracy')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.legend()
        ax.grid(True)
        
    # Hide empty subplots if any
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved train/test history plot to {save_path}")
    plt.close()
