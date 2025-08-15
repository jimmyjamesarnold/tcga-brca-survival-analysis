"""Custom survival analysis utilities.

This module provides survival analysis functions that work around
scikit-survival compatibility issues.
"""

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
import matplotlib.pyplot as plt
import seaborn as sns


def prepare_survival_data(clinical_df, duration_col='survival_time', event_col='event'):
    """
    Prepare survival data for analysis.
    
    Args:
        clinical_df: DataFrame with clinical data
        duration_col: Name of duration column
        event_col: Name of event column
        
    Returns:
        DataFrame ready for survival analysis
    """
    df = clinical_df.copy()
    
    # Remove invalid survival times
    df = df[(df[duration_col] > 0) & (df[duration_col].notna())]
    df = df[df[event_col].notna()]
    
    return df


def fit_cox_model(df, duration_col='survival_time', event_col='event', covariates=None):
    """
    Fit Cox proportional hazards model using lifelines.
    
    Args:
        df: DataFrame with survival data and covariates
        duration_col: Name of duration column
        event_col: Name of event column  
        covariates: List of covariate columns
        
    Returns:
        Fitted CoxPHFitter object
    """
    if covariates is None:
        # Use all numeric columns except survival columns
        covariates = df.select_dtypes(include=[np.number]).columns.tolist()
        covariates = [c for c in covariates if c not in [duration_col, event_col]]
    
    # Prepare data
    model_df = df[[duration_col, event_col] + covariates].copy()
    model_df = model_df.dropna()
    
    # Fit model
    cph = CoxPHFitter()
    cph.fit(model_df, duration_col=duration_col, event_col=event_col)
    
    return cph


def calculate_concordance_index(predictions, durations, events):
    """
    Calculate concordance index (C-index) for survival predictions.
    
    Args:
        predictions: Risk scores or survival predictions
        durations: Survival times
        events: Event indicators (1=event, 0=censored)
        
    Returns:
        C-index value
    """
    return concordance_index(durations, predictions, events)


def plot_kaplan_meier(df, duration_col='survival_time', event_col='event', 
                     group_col=None, ax=None):
    """
    Plot Kaplan-Meier survival curves.
    
    Args:
        df: DataFrame with survival data
        duration_col: Name of duration column
        event_col: Name of event column
        group_col: Column to group by (optional)
        ax: Matplotlib axes object
        
    Returns:
        Matplotlib axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    if group_col is None:
        # Single survival curve
        kmf = KaplanMeierFitter()
        kmf.fit(df[duration_col], df[event_col])
        kmf.plot_survival_function(ax=ax)
    else:
        # Grouped survival curves
        groups = df[group_col].unique()
        colors = sns.color_palette("husl", len(groups))
        
        for i, group in enumerate(groups):
            group_data = df[df[group_col] == group]
            kmf = KaplanMeierFitter()
            kmf.fit(group_data[duration_col], group_data[event_col], label=str(group))
            kmf.plot_survival_function(ax=ax, color=colors[i])
    
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Survival Probability')
    ax.set_title('Kaplan-Meier Survival Curves')
    
    return ax


class CustomSurvivalModel:
    """
    Custom survival model using XGBoost with survival objective.
    
    This provides an alternative to scikit-survival for gradient boosting
    survival models.
    """
    
    def __init__(self, **params):
        """Initialize model with XGBoost parameters."""
        import xgboost as xgb
        
        default_params = {
            'objective': 'survival:cox',
            'eval_metric': 'cox-nloglik',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100
        }
        default_params.update(params)
        
        self.model = xgb.XGBRegressor(**default_params)
        self.is_fitted = False
    
    def fit(self, X, y_durations, y_events):
        """
        Fit survival model.
        
        Args:
            X: Feature matrix
            y_durations: Survival times
            y_events: Event indicators
        """
        # XGBoost survival expects negative duration for censored observations
        y_train = np.where(y_events == 1, y_durations, -y_durations)
        
        self.model.fit(X, y_train)
        self.is_fitted = True
        
        return self
    
    def predict(self, X):
        """Predict risk scores."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        return self.model.predict(X)
    
    def score(self, X, y_durations, y_events):
        """Calculate C-index score."""
        predictions = self.predict(X)
        return calculate_concordance_index(predictions, y_durations, y_events)
