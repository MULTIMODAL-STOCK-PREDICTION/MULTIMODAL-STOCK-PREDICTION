import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
import logging

logger = logging.getLogger(__name__)

def select_features(X_train, y_train, feature_names, max_features=10):
    """
    Select most important features using Random Forest.
    
    Args:
        X_train (np.array): Training features.
        y_train (np.array): Training labels.
        feature_names (list): List of feature names.
        max_features (int): Maximum number of features to select (approximate).
        
    Returns:
        selected_features (list): List of selected feature names.
        selector (SelectFromModel): Fitted selector object.
    """
    logger.info("Performing Feature Selection...")
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # Select features based on importance weight
    # threshold="mean" selects features with importance > mean importance
    # We can also use max_features with SelectFromModel if we use a threshold that filters enough
    # Or we can just sort and pick top N manually if SelectFromModel is too rigid
    
    selector = SelectFromModel(rf, prefit=True, max_features=max_features, threshold=-np.inf)
    # Note: max_features in SelectFromModel requires threshold=-np.inf to select top max_features
    
    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i, selected in enumerate(selected_mask) if selected]
    
    logger.info(f"Selected {len(selected_features)} features: {selected_features}")
    
    return selected_features, selector
