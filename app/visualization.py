import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import os


sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)


def plot_price_chart(df: pd.DataFrame,
                    price_col: str = 'Close',
                    volume_col: Optional[str] = 'Volume',
                    save_path: Optional[str] = None):
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={'height_ratios': [3, 1]})
    
    axes[0].plot(df['Date'], df[price_col], linewidth=1.5, label='Close Price')
    
    if 'SMA_20' in df.columns:
        axes[0].plot(df['Date'], df['SMA_20'], label='SMA 20', alpha=0.7)
    if 'SMA_50' in df.columns:
        axes[0].plot(df['Date'], df['SMA_50'], label='SMA 50', alpha=0.7)
    
    axes[0].set_title('Stock Price Chart', fontsize=16, fontweight='bold', pad=20)
    axes[0].set_ylabel('Price ($)', fontsize=12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    if volume_col and volume_col in df.columns:
        axes[1].bar(df['Date'], df[volume_col], alpha=0.6, color='gray')
        axes[1].set_ylabel('Volume', fontsize=12)
        axes[1].set_xlabel('Date', fontsize=12)
        axes[1].grid(alpha=0.3)
    else:
        axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_technical_indicators(df: pd.DataFrame, save_path: Optional[str] = None):
    
    fig, axes = plt.subplots(4, 1, figsize=(16, 12))
    
    axes[0].plot(df['Date'], df['Close'], label='Close Price', linewidth=1.5)
    if 'BB_Upper' in df.columns:
        axes[0].fill_between(df['Date'], df['BB_Upper'], df['BB_Lower'], alpha=0.2, label='Bollinger Bands')
    axes[0].set_title('Price with Bollinger Bands', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    if 'RSI' in df.columns:
        axes[1].plot(df['Date'], df['RSI'], color='purple', linewidth=1.5)
        axes[1].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought')
        axes[1].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold')
        axes[1].set_title('RSI', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('RSI', fontsize=10)
        axes[1].set_ylim(0, 100)
        axes[1].legend()
        axes[1].grid(alpha=0.3)
    
    if 'MACD' in df.columns:
        axes[2].plot(df['Date'], df['MACD'], label='MACD', linewidth=1.5)
        if 'MACD_Signal' in df.columns:
            axes[2].plot(df['Date'], df['MACD_Signal'], label='Signal', linewidth=1.5)
        axes[2].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[2].set_title('MACD', fontsize=12, fontweight='bold')
        axes[2].set_ylabel('MACD', fontsize=10)
        axes[2].legend()
        axes[2].grid(alpha=0.3)
    
    if 'Volume' in df.columns:
        axes[3].bar(df['Date'], df['Volume'], alpha=0.6, color='gray')
        axes[3].set_title('Volume', fontsize=12, fontweight='bold')
        axes[3].set_ylabel('Volume', fontsize=10)
        axes[3].set_xlabel('Date', fontsize=12)
        axes[3].grid(alpha=0.3)
    
    plt.suptitle('Technical Indicators', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_correlation_heatmap(correlation_matrix: pd.DataFrame, save_path: Optional[str] = None):
    
    plt.figure(figsize=(14, 12))
    
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    
    sns.heatmap(correlation_matrix, 
                mask=mask,
                annot=True, 
                fmt='.2f', 
                cmap='coolwarm', 
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    
    plt.title('Correlation Matrix Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_rolling_correlation(rolling_corr: pd.Series, 
                            ticker1: str,
                            ticker2: str,
                            save_path: Optional[str] = None):
    
    plt.figure(figsize=(14, 6))
    plt.plot(rolling_corr.index, rolling_corr.values, linewidth=2)
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.title(f'Rolling Correlation: {ticker1} vs {ticker2}', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Correlation', fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_returns_distribution(df: pd.DataFrame, 
                             price_col: str = 'Close',
                             save_path: Optional[str] = None):
    
    returns = df[price_col].pct_change().dropna()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    axes[0].hist(returns, bins=50, edgecolor='black', alpha=0.7)
    axes[0].axvline(returns.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {returns.mean():.4f}')
    axes[0].set_title('Returns Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Returns', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    from scipy import stats
    stats.probplot(returns, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (Normality Test)', fontsize=14, fontweight='bold')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_model_performance(metrics: Dict, save_path: Optional[str] = None):
    
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    metric_values = [
        metrics.get('accuracy', 0),
        metrics.get('precision', 0),
        metrics.get('recall', 0),
        metrics.get('f1_score', 0),
        metrics.get('roc_auc', 0)
    ]
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(metric_names, metric_values, color=sns.color_palette("viridis", len(metric_names)))
    plt.ylim(0, 1)
    plt.ylabel('Score', fontsize=12)
    plt.title('Model Performance Metrics', fontsize=16, fontweight='bold', pad=20)
    plt.grid(axis='y', alpha=0.3)
    
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{value:.3f}', ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(confusion_matrix: np.ndarray, save_path: Optional[str] = None):
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15, save_path: Optional[str] = None):
    
    top_features = importance_df.head(top_n)
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(top_features)), top_features['Importance'], color=sns.color_palette("viridis", len(top_features)))
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importance', fontsize=16, fontweight='bold', pad=20)
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_forecast_vs_actual(df: pd.DataFrame,
                           actual_col: str,
                           predicted_col: str,
                           save_path: Optional[str] = None):
    
    plt.figure(figsize=(14, 6))
    plt.plot(df['Date'], df[actual_col], label='Actual', linewidth=2, alpha=0.7)
    plt.plot(df['Date'], df[predicted_col], label='Predicted', linewidth=2, alpha=0.7, linestyle='--')
    plt.title('Forecast vs Actual', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Value', fontsize=12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_sector_comparison(comparison_df: pd.DataFrame,
                          metric: str = 'mean_return',
                          save_path: Optional[str] = None):
    
    plt.figure(figsize=(14, 6))
    bars = plt.barh(comparison_df['Ticker'], comparison_df[metric], color=sns.color_palette("husl", len(comparison_df)))
    plt.xlabel(metric.replace('_', ' ').title(), fontsize=12)
    plt.title(f'Sector Comparison: {metric.replace("_", " ").title()}', fontsize=16, fontweight='bold', pad=20)
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def create_all_visualizations(data_dict: Dict[str, pd.DataFrame],
                            correlation_matrix: Optional[pd.DataFrame] = None,
                            model_metrics: Optional[Dict] = None,
                            feature_importance: Optional[pd.DataFrame] = None,
                            output_dir: str = 'results/visualizations'):
    
    os.makedirs(output_dir, exist_ok=True)
    
    for ticker, df in list(data_dict.items())[:5]:
        plot_price_chart(df, save_path=os.path.join(output_dir, f'{ticker}_price_chart.png'))
        plot_technical_indicators(df, save_path=os.path.join(output_dir, f'{ticker}_indicators.png'))
        plot_returns_distribution(df, save_path=os.path.join(output_dir, f'{ticker}_returns_dist.png'))
    
    if correlation_matrix is not None:
        plot_correlation_heatmap(correlation_matrix, save_path=os.path.join(output_dir, 'correlation_heatmap.png'))
    
    if model_metrics is not None:
        plot_model_performance(model_metrics, save_path=os.path.join(output_dir, 'model_performance.png'))
        if 'confusion_matrix' in model_metrics:
            cm = np.array(model_metrics['confusion_matrix'])
            plot_confusion_matrix(cm, save_path=os.path.join(output_dir, 'confusion_matrix.png'))
    
    if feature_importance is not None:
        plot_feature_importance(feature_importance, save_path=os.path.join(output_dir, 'feature_importance.png'))

