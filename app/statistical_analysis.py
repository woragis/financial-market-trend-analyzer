import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Optional


def calculate_descriptive_stats(df: pd.DataFrame, price_col: str = 'Close') -> Dict:
    returns = df[price_col].pct_change().dropna()
    
    stats_dict = {
        'mean_return': returns.mean(),
        'median_return': returns.median(),
        'std_return': returns.std(),
        'volatility_annual': returns.std() * np.sqrt(252),
        'skewness': returns.skew(),
        'kurtosis': returns.kurtosis(),
        'min_return': returns.min(),
        'max_return': returns.max(),
        'total_return': (df[price_col].iloc[-1] / df[price_col].iloc[0] - 1),
        'sharpe_ratio': (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
    }
    
    return stats_dict


def calculate_max_drawdown(df: pd.DataFrame, price_col: str = 'Close') -> Dict:
    cumulative = (1 + df[price_col].pct_change()).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    
    max_dd = drawdown.min()
    max_dd_date = drawdown.idxmin()
    
    return {
        'max_drawdown': max_dd,
        'max_drawdown_date': max_dd_date,
        'drawdown_series': drawdown
    }


def calculate_value_at_risk(returns: pd.Series, confidence_level: float = 0.05) -> float:
    return returns.quantile(confidence_level)


def test_normality(returns: pd.Series) -> Dict:
    shapiro_stat, shapiro_p = stats.shapiro(returns.dropna().head(5000))
    jarque_bera_stat, jb_p = stats.jarque_bera(returns.dropna())
    
    return {
        'shapiro_statistic': shapiro_stat,
        'shapiro_pvalue': shapiro_p,
        'jarque_bera_statistic': jarque_bera_stat,
        'jarque_bera_pvalue': jb_p,
        'is_normal': shapiro_p > 0.05
    }


def calculate_rolling_statistics(df: pd.DataFrame, 
                                price_col: str = 'Close',
                                window: int = 20) -> pd.DataFrame:
    
    df = df.copy()
    returns = df[price_col].pct_change()
    
    df['Rolling_Mean'] = returns.rolling(window=window).mean()
    df['Rolling_Std'] = returns.rolling(window=window).std()
    df['Rolling_Volatility'] = df['Rolling_Std'] * np.sqrt(252)
    df['Rolling_Sharpe'] = (df['Rolling_Mean'] / df['Rolling_Std']) * np.sqrt(252)
    
    return df


def analyze_volatility_clustering(df: pd.DataFrame, 
                                 price_col: str = 'Close',
                                 window: int = 20) -> Dict:
    
    returns = df[price_col].pct_change().dropna()
    volatility = returns.rolling(window=window).std()
    
    volatility_autocorr = volatility.autocorr(lag=1)
    
    high_vol_periods = (volatility > volatility.quantile(0.75)).sum()
    low_vol_periods = (volatility < volatility.quantile(0.25)).sum()
    
    return {
        'volatility_autocorrelation': volatility_autocorr,
        'high_volatility_periods': high_vol_periods,
        'low_volatility_periods': low_vol_periods,
        'volatility_series': volatility
    }


def detect_market_regimes(df: pd.DataFrame, 
                         price_col: str = 'Close',
                         window: int = 50) -> pd.DataFrame:
    
    df = df.copy()
    returns = df[price_col].pct_change()
    volatility = returns.rolling(window=window).std()
    trend = df[price_col].rolling(window=window).mean()
    
    df['Regime'] = 'Neutral'
    df.loc[(returns > 0) & (volatility < volatility.quantile(0.5)), 'Regime'] = 'Bull_LowVol'
    df.loc[(returns > 0) & (volatility >= volatility.quantile(0.5)), 'Regime'] = 'Bull_HighVol'
    df.loc[(returns <= 0) & (volatility < volatility.quantile(0.5)), 'Regime'] = 'Bear_LowVol'
    df.loc[(returns <= 0) & (volatility >= volatility.quantile(0.5)), 'Regime'] = 'Bear_HighVol'
    
    return df


def calculate_beta(stock_returns: pd.Series, market_returns: pd.Series) -> float:
    covariance = np.cov(stock_returns, market_returns)[0][1]
    market_variance = np.var(market_returns)
    
    if market_variance == 0:
        return 0
    
    beta = covariance / market_variance
    return beta


def analyze_seasonality(df: pd.DataFrame, price_col: str = 'Close') -> Dict:
    df = df.copy()
    df['Returns'] = df[price_col].pct_change()
    
    monthly_returns = df.groupby(df['Date'].dt.month)['Returns'].mean()
    daily_returns = df.groupby(df['Date'].dt.dayofweek)['Returns'].mean()
    quarterly_returns = df.groupby(df['Date'].dt.quarter)['Returns'].mean()
    
    return {
        'monthly_returns': monthly_returns.to_dict(),
        'daily_returns': daily_returns.to_dict(),
        'quarterly_returns': quarterly_returns.to_dict(),
        'best_month': monthly_returns.idxmax(),
        'worst_month': monthly_returns.idxmin(),
        'best_day': daily_returns.idxmax(),
        'worst_day': daily_returns.idxmin()
    }


def perform_comprehensive_analysis(df: pd.DataFrame, 
                                  price_col: str = 'Close') -> Dict:
    
    returns = df[price_col].pct_change().dropna()
    
    descriptive = calculate_descriptive_stats(df, price_col)
    drawdown = calculate_max_drawdown(df, price_col)
    normality = test_normality(returns)
    var_95 = calculate_value_at_risk(returns, 0.05)
    var_99 = calculate_value_at_risk(returns, 0.01)
    volatility_clustering = analyze_volatility_clustering(df, price_col)
    seasonality = analyze_seasonality(df, price_col)
    
    analysis_results = {
        'descriptive_stats': descriptive,
        'max_drawdown': drawdown['max_drawdown'],
        'max_drawdown_date': drawdown['max_drawdown_date'],
        'normality_test': normality,
        'var_95': var_95,
        'var_99': var_99,
        'volatility_clustering': volatility_clustering,
        'seasonality': seasonality
    }
    
    return analysis_results


def compare_multiple_assets(data_dict: Dict[str, pd.DataFrame],
                           price_col: str = 'Close') -> pd.DataFrame:
    
    comparison_data = []
    
    for ticker, df in data_dict.items():
        stats = calculate_descriptive_stats(df, price_col)
        stats['Ticker'] = ticker
        comparison_data.append(stats)
    
    comparison_df = pd.DataFrame(comparison_data)
    return comparison_df

