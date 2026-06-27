import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple


def calculate_correlation_matrix(data_dict: Dict[str, pd.DataFrame],
                                price_col: str = 'Close',
                                method: str = 'pearson') -> pd.DataFrame:
    
    returns_dict = {}
    
    for ticker, df in data_dict.items():
        returns = df[price_col].pct_change().dropna()
        returns_dict[ticker] = returns
    
    returns_df = pd.DataFrame(returns_dict)
    returns_df = returns_df.dropna()
    
    correlation_matrix = returns_df.corr(method=method)
    
    return correlation_matrix


def calculate_rolling_correlation(data_dict: Dict[str, pd.DataFrame],
                                   ticker1: str,
                                   ticker2: str,
                                   price_col: str = 'Close',
                                   window: int = 60) -> pd.Series:
    
    if ticker1 not in data_dict or ticker2 not in data_dict:
        raise ValueError(f"Tickers not found in data dictionary")
    
    df1 = data_dict[ticker1]
    df2 = data_dict[ticker2]
    
    returns1 = df1[price_col].pct_change()
    returns2 = df2[price_col].pct_change()
    
    aligned_returns = pd.DataFrame({
        ticker1: returns1,
        ticker2: returns2
    }).dropna()
    
    rolling_corr = aligned_returns[ticker1].rolling(window=window).corr(aligned_returns[ticker2])
    
    return rolling_corr


def identify_strong_correlations(correlation_matrix: pd.DataFrame,
                                threshold: float = 0.7) -> List[Tuple[str, str, float]]:
    
    strong_correlations = []
    
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            ticker1 = correlation_matrix.columns[i]
            ticker2 = correlation_matrix.columns[j]
            corr_value = correlation_matrix.iloc[i, j]
            
            if abs(corr_value) >= threshold:
                strong_correlations.append((ticker1, ticker2, corr_value))
    
    strong_correlations.sort(key=lambda x: abs(x[2]), reverse=True)
    
    return strong_correlations


def analyze_sector_correlations(data_dict: Dict[str, pd.DataFrame],
                               sector_mapping: Optional[Dict[str, str]] = None) -> Dict:
    
    correlation_matrix = calculate_correlation_matrix(data_dict)
    
    if sector_mapping:
        sector_correlations = {}
        
        for sector, tickers in sector_mapping.items():
            sector_tickers = [t for t in tickers if t in correlation_matrix.columns]
            if len(sector_tickers) > 1:
                sector_matrix = correlation_matrix.loc[sector_tickers, sector_tickers]
                avg_correlation = sector_matrix.values[np.triu_indices_from(sector_matrix.values, k=1)].mean()
                sector_correlations[sector] = avg_correlation
        
        return {
            'full_correlation_matrix': correlation_matrix,
            'sector_correlations': sector_correlations,
            'strong_correlations': identify_strong_correlations(correlation_matrix)
        }
    
    return {
        'full_correlation_matrix': correlation_matrix,
        'strong_correlations': identify_strong_correlations(correlation_matrix)
    }


def calculate_correlation_stability(data_dict: Dict[str, pd.DataFrame],
                                   ticker1: str,
                                   ticker2: str,
                                   price_col: str = 'Close',
                                   window: int = 60,
                                   step: int = 30) -> Dict:
    
    rolling_corr = calculate_rolling_correlation(data_dict, ticker1, ticker2, price_col, window)
    
    stability_metrics = {
        'mean_correlation': rolling_corr.mean(),
        'std_correlation': rolling_corr.std(),
        'min_correlation': rolling_corr.min(),
        'max_correlation': rolling_corr.max(),
        'correlation_range': rolling_corr.max() - rolling_corr.min(),
        'stability_score': 1 - (rolling_corr.std() / (rolling_corr.max() - rolling_corr.min() + 1e-10))
    }
    
    return stability_metrics


def find_correlation_clusters(correlation_matrix: pd.DataFrame,
                            n_clusters: int = 5) -> Dict[str, int]:
    
    from sklearn.cluster import AgglomerativeClustering
    
    distance_matrix = 1 - correlation_matrix
    clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='average')
    cluster_labels = clustering.fit_predict(distance_matrix)
    
    cluster_dict = {
        ticker: int(label) 
        for ticker, label in zip(correlation_matrix.columns, cluster_labels)
    }
    
    return cluster_dict


def analyze_correlation_by_regime(data_dict: Dict[str, pd.DataFrame],
                                 regime_indicator: pd.Series,
                                 price_col: str = 'Close') -> Dict[str, pd.DataFrame]:
    
    correlation_by_regime = {}
    
    unique_regimes = regime_indicator.unique()
    
    for regime in unique_regimes:
        regime_mask = regime_indicator == regime
        
        regime_data_dict = {}
        for ticker, df in data_dict.items():
            regime_df = df[regime_mask].copy()
            if len(regime_df) > 30:
                regime_data_dict[ticker] = regime_df
        
        if len(regime_data_dict) > 1:
            regime_correlation = calculate_correlation_matrix(regime_data_dict, price_col)
            correlation_by_regime[regime] = regime_correlation
    
    return correlation_by_regime


def calculate_pairwise_correlations(data_dict: Dict[str, pd.DataFrame],
                                    price_col: str = 'Close') -> pd.DataFrame:
    
    tickers = list(data_dict.keys())
    n_tickers = len(tickers)
    
    correlation_pairs = []
    
    for i in range(n_tickers):
        for j in range(i+1, n_tickers):
            ticker1 = tickers[i]
            ticker2 = tickers[j]
            
            df1 = data_dict[ticker1]
            df2 = data_dict[ticker2]
            
            returns1 = df1[price_col].pct_change()
            returns2 = df2[price_col].pct_change()
            
            aligned = pd.DataFrame({ticker1: returns1, ticker2: returns2}).dropna()
            
            if len(aligned) > 30:
                correlation = aligned[ticker1].corr(aligned[ticker2])
                correlation_pairs.append({
                    'Ticker1': ticker1,
                    'Ticker2': ticker2,
                    'Correlation': correlation
                })
    
    return pd.DataFrame(correlation_pairs)


def get_sector_mapping() -> Dict[str, List[str]]:
    return {
        'Technology': ['XLK', 'AAPL', 'MSFT', 'GOOGL', 'NVDA'],
        'Healthcare': ['XLV', 'JNJ', 'PFE', 'UNH'],
        'Financial': ['XLF', 'JPM', 'BAC', 'WFC'],
        'Energy': ['XLE', 'XOM', 'CVX'],
        'Industrial': ['XLI', 'BA', 'CAT'],
        'Consumer': ['XLY', 'AMZN', 'TSLA'],
        'Utilities': ['XLU'],
        'Real Estate': ['XLRE']
    }

