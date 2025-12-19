import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb
import joblib
import os

# Create output directory for artifacts if it doesn't exist
OUTPUT_DIR = 'src/second/artifacts'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def load_and_preprocess_data(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    # Preprocessing
    print("Preprocessing data...")
    
    # Drop Tarih column as requested
    if 'Tarih' in df.columns:
        df = df.drop('Tarih', axis=1)
        
    # Handle Hisse_Adi using LabelEncoder
    le = LabelEncoder()
    if 'Hisse_Adi' in df.columns:
        df['Hisse_Adi'] = le.fit_transform(df['Hisse_Adi'])
        
    # Drop rows with NaN values
    initial_len = len(df)
    df = df.dropna()
    print(f"Dropped {initial_len - len(df)} rows containing NaNs.")
    
    # Feature Selection
    X = df.drop('Yukselecek_Mi', axis=1)
    y = df['Yukselecek_Mi']
    
    return X, y

def split_data(X, y):
    # Desired split: 70% Train, 10% Validation, 20% Test
    # First split: Train+Val (80%) and Test (20%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # Second split: Train (70% of total) and Val (10% of total)
    # Since X_train_val is 80% of total, we need 10/80 = 0.125 of it to be validation
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.125, random_state=42, stratify=y_train_val)
    
    print(f"Data Split Shapes: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
    return X_train, X_val, X_test, y_train, y_val, y_test

def train_models(X_train, y_train):
    print("Training models...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(probability=True),
        "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
        "Gradient Boosting": GradientBoostingClassifier(),
        "AdaBoost": AdaBoostClassifier(),
        "KNN": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB()
    }
    
    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
    return trained_models

def evaluate_models(models, X, y, set_name="Validation"):
    print(f"\nEvaluating on {set_name} set...")
    results = []
    
    for name, model in models.items():
        y_pred = model.predict(X)
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        
        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        })
        
    results_df = pd.DataFrame(results)
    print(results_df)
    return results_df

def visualize_results(models, X_test, y_test, results_df):
    print("\nGenerating visualizations...")
    
    # 1. Model Comparison Chart
    plt.figure(figsize=(12, 6))
    melted_results = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    sns.barplot(x="Model", y="Score", hue="Metric", data=melted_results)
    plt.title("Model Performance Comparison")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/model_comparison.png")
    plt.close()
    
    # 2. ROC Curves
    plt.figure(figsize=(10, 8))
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')
            
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    plt.savefig(f"{OUTPUT_DIR}/roc_curves.png")
    plt.close()
    
    # 3. Feature Importance (for Random Forest)
    if "Random Forest" in models:
        rf_model = models["Random Forest"]
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        feature_names = X_test.columns
        
        plt.figure(figsize=(12, 6))
        plt.title("Feature Importance (Random Forest)")
        plt.bar(range(X_test.shape[1]), importances[indices], align="center")
        plt.xticks(range(X_test.shape[1]), feature_names[indices], rotation=90)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/feature_importance_rf.png")
        plt.close()

    # 4. Confusion Matrices
    for name, model in models.items():
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/confusion_matrix_{name.replace(' ', '_')}.png")
        plt.close()

def main():
    # Filepath relative to the script execution location
    # Assuming running from project root
    filepath = 'data/newsdata/ML_Classification_Dataset (1).csv'
    
    if not os.path.exists(filepath):
        # Try absolute path if relative fails, or adjust based on where user runs it
        # Fallback for the user's specific environment mentioned in prompt:
        filepath = r'c:\Users\m_ali\Desktop\projects\MULTIMODAL-STOCK-PREDICTION\data\newsdata\ML_Classification_Dataset (1).csv'

    X, y = load_and_preprocess_data(filepath)
    
    # Standard Scaling
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X_scaled, y)
    
    trained_models = train_models(X_train, y_train)
    
    # Validation
    val_results = evaluate_models(trained_models, X_val, y_val, set_name="Validation")
    
    # Test
    test_results = evaluate_models(trained_models, X_test, y_test, set_name="Test")
    
    visualize_results(trained_models, X_test, y_test, test_results)
    
    # Save best model based on Validation F1 Score
    best_model_name = val_results.sort_values(by="F1-Score", ascending=False).iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    print(f"\nBest Model identified: {best_model_name}")
    
    joblib.dump(best_model, f"{OUTPUT_DIR}/best_model.pkl")
    print(f"Saved best model to {OUTPUT_DIR}/best_model.pkl")
    print(f"All artifacts saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
