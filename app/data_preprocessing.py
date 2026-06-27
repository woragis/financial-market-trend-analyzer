import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime


def clean_price_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    elif df.index.name == 'Date' or isinstance(df.index, pd.DatetimeIndex):
        df.reset_index(inplace=True)
        if 'Date' not in df.columns:
            df.rename(columns={df.columns[0]: 'Date'}, inplace=True)
    
    required_columns = ['Open', 'High', 'Low', 'Close']
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    df = df[df['Close'] > 0]
    df = df[df['High'] >= df['Low']]
    df = df[df['High'] >= df['Close']]
    df = df[df['Low'] <= df['Close']]
    
    df = df.sort_values('Date')
    df = df.drop_duplicates(subset=['Date'], keep='last')
    
    if 'Volume' in df.columns:
        df['Volume'] = df['Volume'].fillna(0)
        df = df[df['Volume'] >= 0]
    
    return df


def handle_missing_data(df: pd.DataFrame, method: str = 'forward_fill') -> pd.DataFrame:
    df = df.copy()
    
    price_columns = ['Open', 'High', 'Low', 'Close']
    
    if method == 'forward_fill':
        df[price_columns] = df[price_columns].fillna(method='ffill')
    elif method == 'interpolate':
        df[price_columns] = df[price_columns].interpolate(method='linear')
    elif method == 'drop':
        df = df.dropna(subset=price_columns)
    
    return df


def calculate_returns(df: pd.DataFrame, price_col: str = 'Close') -> pd.DataFrame:
    df = df.copy()
    df['Returns'] = df[price_col].pct_change()
    df['Log_Returns'] = np.log(df[price_col] / df[price_col].shift(1))
    return df


def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume'] if 'Volume' in df.columns else None
    
    df['SMA_20'] = close.rolling(window=20).mean()
    df['SMA_50'] = close.rolling(window=50).mean()
    df['SMA_200'] = close.rolling(window=200).mean()
    
    df['EMA_12'] = close.ewm(span=12, adjust=False).mean()
    df['EMA_26'] = close.ewm(span=26, adjust=False).mean()
    
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    df['BB_Middle'] = close.rolling(window=20).mean()
    bb_std = close.rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
    df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
    df['BB_Position'] = (close - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
    
    high_low = high - low
    high_close = np.abs(high - close.shift())
    low_close = np.abs(low - close.shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    df['ATR'] = true_range.rolling(window=14).mean()
    
    if volume is not None:
        df['Volume_SMA'] = volume.rolling(window=20).mean()
        df['Volume_Ratio'] = volume / df['Volume_SMA']
    
    df['Price_Change'] = close.pct_change()
    df['High_Low_Range'] = (high - low) / close
    df['Price_Position'] = (close - low) / (high - low)
    
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    df['Day_of_Week'] = df['Date'].dt.dayofweek
    df['Month'] = df['Date'].dt.month
    df['Quarter'] = df['Date'].dt.quarter
    
    df['Price_vs_SMA20'] = (df['Close'] - df['SMA_20']) / df['SMA_20']
    df['Price_vs_SMA50'] = (df['Close'] - df['SMA_50']) / df['SMA_50']
    df['SMA20_vs_SMA50'] = (df['SMA_20'] - df['SMA_50']) / df['SMA_50']
    
    df['Volatility'] = df['Returns'].rolling(window=20).std() * np.sqrt(252)
    
    df['Momentum'] = df['Close'] / df['Close'].shift(10) - 1
    
    return df


def create_target_variable(df: pd.DataFrame, 
                          forecast_days: int = 5,
                          threshold: float = 0.005) -> pd.DataFrame:
    
    df = df.copy()
    
    future_return = df['Close'].shift(-forecast_days) / df['Close'] - 1
    
    df['Trend_Target'] = (future_return > threshold).astype(int)
    df['Trend_Target_Value'] = future_return
    
    return df


def preprocess_pipeline(data_dict: Dict[str, pd.DataFrame],
                       calculate_indicators: bool = True,
                       create_target: bool = True,
                       forecast_days: int = 5) -> Dict[str, pd.DataFrame]:
    
    processed_dict = {}
    
    for ticker, df in data_dict.items():
        df_clean = clean_price_data(df)
        df_clean = handle_missing_data(df_clean)
        df_clean = calculate_returns(df_clean)
        
        if calculate_indicators:
            df_clean = calculate_technical_indicators(df_clean)
            df_clean = create_features(df_clean)
        
        if create_target:
            df_clean = create_target_variable(df_clean, forecast_days=forecast_days)
        
        processed_dict[ticker] = df_clean
    
    return processed_dict


def combine_ticker_data(data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    combined_list = []
    
    for ticker, df in data_dict.items():
        df_copy = df.copy()
        if 'Ticker' not in df_copy.columns:
            df_copy['Ticker'] = ticker
        combined_list.append(df_copy)
    
    combined_df = pd.concat(combined_list, ignore_index=True)
    return combined_df


def prepare_model_features(df: pd.DataFrame, 
                          feature_columns: Optional[List[str]] = None) -> pd.DataFrame:
    
    if feature_columns is None:
        feature_columns = [
            'Returns', 'Log_Returns', 'RSI', 'MACD', 'MACD_Signal',
            'BB_Position', 'ATR', 'Volatility', 'Momentum',
            'Price_vs_SMA20', 'Price_vs_SMA50', 'SMA20_vs_SMA50',
            'Volume_Ratio', 'High_Low_Range', 'Price_Position',
            'Day_of_Week', 'Month', 'Quarter'
        ]
    
    available_features = [col for col in feature_columns if col in df.columns]
    
    feature_df = df[['Date', 'Ticker'] + available_features].copy()
    
    feature_df = feature_df.dropna()
    
    return feature_df

