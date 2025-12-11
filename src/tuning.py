import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import logging

logger = logging.getLogger(__name__)

def tune_random_forest(X_train, y_train, n_iter=20, cv_splits=5):
    """
    Tune Random Forest hyperparameters using RandomizedSearchCV.
    """
    logger.info("Tuning Random Forest...")
    
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    }
    
    rf = RandomForestClassifier(random_state=42)
    
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    
    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=tscv,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    logger.info(f"Best Random Forest Params: {random_search.best_params_}")
    logger.info(f"Best Random Forest CV Score: {random_search.best_score_:.4f}")
    
    return random_search.best_estimator_

def tune_xgboost(X_train, y_train, n_iter=20, cv_splits=5):
    """
    Tune XGBoost hyperparameters using RandomizedSearchCV.
    """
    logger.info("Tuning XGBoost...")
    
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7, 10],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2]
    }
    
    xgb_model = xgb.XGBClassifier(
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    
    random_search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=tscv,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    logger.info(f"Best XGBoost Params: {random_search.best_params_}")
    logger.info(f"Best XGBoost CV Score: {random_search.best_score_:.4f}")
    
    return random_search.best_estimator_
