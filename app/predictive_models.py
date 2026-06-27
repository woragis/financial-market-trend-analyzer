import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from typing import Dict, List, Optional, Tuple
import joblib
import os


def prepare_training_data(df: pd.DataFrame,
                         feature_columns: List[str],
                         target_column: str = 'Trend_Target',
                         test_size: float = 0.2) -> Tuple:
    
    feature_data = df[feature_columns].dropna()
    target_data = df.loc[feature_data.index, target_column]
    
    aligned_data = pd.concat([feature_data, target_data], axis=1).dropna()
    
    X = aligned_data[feature_columns]
    y = aligned_data[target_column]
    
    split_idx = int(len(X) * (1 - test_size))
    
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    
    return X_train, X_test, y_train, y_test


def train_random_forest(X_train: pd.DataFrame,
                       y_train: pd.Series,
                       n_estimators: int = 100,
                       max_depth: int = 10,
                       random_state: int = 42) -> Tuple:
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    return model


def train_xgboost(X_train: pd.DataFrame,
                 y_train: pd.Series,
                 n_estimators: int = 100,
                 max_depth: int = 6,
                 learning_rate: float = 0.1,
                 random_state: int = 42) -> Tuple:
    
    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    return model


def train_logistic_regression(X_train: pd.DataFrame,
                            y_train: pd.Series,
                            random_state: int = 42) -> Tuple:
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    
    return model, scaler


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, scaler: Optional = None) -> Dict:
    
    if scaler is not None:
        X_test_scaled = scaler.transform(X_test)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1_score': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0,
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }
    
    return metrics


def train_ensemble_model(X_train: pd.DataFrame,
                        y_train: pd.Series,
                        models: Optional[List] = None) -> Tuple:
    
    if models is None:
        rf_model = train_random_forest(X_train, y_train)
        xgb_model = train_xgboost(X_train, y_train)
        models = [rf_model, xgb_model]
    
    from sklearn.ensemble import VotingClassifier
    
    ensemble = VotingClassifier(
        estimators=[
            ('rf', models[0]),
            ('xgb', models[1])
        ],
        voting='soft'
    )
    
    ensemble.fit(X_train, y_train)
    
    return ensemble, models


def find_best_model(X_train: pd.DataFrame,
                   y_train: pd.Series,
                   X_test: pd.DataFrame,
                   y_test: pd.Series,
                   target_accuracy: float = 0.72) -> Dict:
    
    models_to_test = {
        'RandomForest': train_random_forest(X_train, y_train, n_estimators=200, max_depth=15),
        'XGBoost': train_xgboost(X_train, y_train, n_estimators=200, max_depth=8, learning_rate=0.05),
        'LogisticRegression': train_logistic_regression(X_train, y_train)
    }
    
    best_model = None
    best_metrics = None
    best_name = None
    best_scaler = None
    
    for name, model_result in models_to_test.items():
        if name == 'LogisticRegression':
            model, scaler = model_result
        else:
            model = model_result
            scaler = None
        
        metrics = evaluate_model(model, X_test, y_test, scaler)
        
        if best_metrics is None or metrics['accuracy'] > best_metrics['accuracy']:
            best_model = model
            best_metrics = metrics
            best_name = name
            best_scaler = scaler
    
    if best_metrics['accuracy'] < target_accuracy:
        ensemble, base_models = train_ensemble_model(X_train, y_train)
        ensemble_metrics = evaluate_model(ensemble, X_test, y_test)
        
        if ensemble_metrics['accuracy'] > best_metrics['accuracy']:
            best_model = ensemble
            best_metrics = ensemble_metrics
            best_name = 'Ensemble'
            best_scaler = None
    
    return {
        'model': best_model,
        'name': best_name,
        'metrics': best_metrics,
        'scaler': best_scaler
    }


def get_feature_importance(model, feature_names: List[str], scaler: Optional = None) -> pd.DataFrame:
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    elif hasattr(model, 'estimators_'):
        importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    else:
        return pd.DataFrame()
    
    if len(importances) != len(feature_names):
        return pd.DataFrame()
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    return importance_df


def save_model(model, scaler: Optional, model_name: str, save_dir: str = 'models/saved_models'):
    os.makedirs(save_dir, exist_ok=True)
    
    model_path = os.path.join(save_dir, f"{model_name}.pkl")
    joblib.dump(model, model_path)
    
    if scaler is not None:
        scaler_path = os.path.join(save_dir, f"{model_name}_scaler.pkl")
        joblib.dump(scaler, scaler_path)


def load_model(model_name: str, save_dir: str = 'models/saved_models') -> Tuple:
    model_path = os.path.join(save_dir, f"{model_name}.pkl")
    scaler_path = os.path.join(save_dir, f"{model_name}_scaler.pkl")
    
    model = joblib.load(model_path)
    scaler = None
    
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    
    return model, scaler


def make_predictions(model, X: pd.DataFrame, scaler: Optional = None) -> Tuple:
    
    if scaler is not None:
        X_scaled = scaler.transform(X)
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)
    else:
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
    
    return predictions, probabilities


def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Dict:
    
    tscv = TimeSeriesSplit(n_splits=cv)
    
    scores = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': []
    }
    
    for train_idx, test_idx in tscv.split(X):
        X_train_cv, X_test_cv = X.iloc[train_idx], X.iloc[test_idx]
        y_train_cv, y_test_cv = y.iloc[train_idx], y.iloc[test_idx]
        
        model.fit(X_train_cv, y_train_cv)
        y_pred = model.predict(X_test_cv)
        
        scores['accuracy'].append(accuracy_score(y_test_cv, y_pred))
        scores['precision'].append(precision_score(y_test_cv, y_pred, zero_division=0))
        scores['recall'].append(recall_score(y_test_cv, y_pred, zero_division=0))
        scores['f1'].append(f1_score(y_test_cv, y_pred, zero_division=0))
    
    cv_results = {
        'mean_accuracy': np.mean(scores['accuracy']),
        'std_accuracy': np.std(scores['accuracy']),
        'mean_precision': np.mean(scores['precision']),
        'mean_recall': np.mean(scores['recall']),
        'mean_f1': np.mean(scores['f1'])
    }
    
    return cv_results

