import yfinance as yf
import pandas as pd
import numpy as np
import os
import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import requests


def load_api_config(config_path: str = 'config/api_keys.json') -> Dict:
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return {}


def collect_yahoo_finance_data(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    try:
        stock = yf.Ticker(ticker)
        data = stock.history(period=period, interval=interval)
        if data.empty:
            return pd.DataFrame()
        data['Ticker'] = ticker
        data.reset_index(inplace=True)
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {str(e)}")
        return pd.DataFrame()


def collect_multiple_tickers(tickers: List[str], period: str = "5y", save_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    data_dict = {}
    
    for i, ticker in enumerate(tickers):
        print(f"Collecting data for {ticker} ({i+1}/{len(tickers)})...")
        data = collect_yahoo_finance_data(ticker, period)
        if not data.empty:
            data_dict[ticker] = data
        time.sleep(0.5)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        for ticker, df in data_dict.items():
            ticker_path = os.path.join(save_path, f"{ticker}.csv")
            df.to_csv(ticker_path, index=False)
    
    return data_dict


def collect_sector_etfs() -> List[str]:
    return [
        'XLK', 'XLV', 'XLF', 'XLE', 'XLI', 'XLP', 'XLY', 'XLB', 'XLU', 'XLRE'
    ]


def collect_sp500_tickers() -> List[str]:
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(url)
        sp500_table = tables[0]
        tickers = sp500_table['Symbol'].tolist()
        return tickers
    except Exception as e:
        print(f"Error fetching S&P 500 list: {str(e)}")
        return []


def collect_alpha_vantage_data(symbol: str, api_key: str, function: str = "TIME_SERIES_DAILY") -> Optional[pd.DataFrame]:
    base_url = "https://www.alphavantage.co/query"
    params = {
        'function': function,
        'symbol': symbol,
        'apikey': api_key,
        'outputsize': 'full',
        'datatype': 'json'
    }
    
    try:
        response = requests.get(base_url, params=params)
        data = response.json()
        
        if 'Time Series (Daily)' in data:
            df = pd.DataFrame(data['Time Series (Daily)']).T
            df.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            df = df.astype(float)
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            df['Ticker'] = symbol
            df.reset_index(inplace=True)
            df.rename(columns={'index': 'Date'}, inplace=True)
            return df
        else:
            print(f"Error in Alpha Vantage response for {symbol}")
            return None
    except Exception as e:
        print(f"Error fetching Alpha Vantage data for {symbol}: {str(e)}")
        return None


def load_cached_data(ticker: str, cache_dir: str = 'data/historical') -> Optional[pd.DataFrame]:
    cache_path = os.path.join(cache_dir, f"{ticker}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    return None


def save_data_cache(df: pd.DataFrame, ticker: str, cache_dir: str = 'data/historical'):
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{ticker}.csv")
    df.to_csv(cache_path, index=False)


def collect_historical_data(tickers: List[str], 
                           period: str = "5y",
                           use_cache: bool = True,
                           cache_dir: str = 'data/historical',
                           save_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    
    data_dict = {}
    
    for ticker in tickers:
        if use_cache:
            cached_data = load_cached_data(ticker, cache_dir)
            if cached_data is not None:
                data_dict[ticker] = cached_data
                print(f"Loaded cached data for {ticker}")
                continue
        
        data = collect_yahoo_finance_data(ticker, period)
        if not data.empty:
            data_dict[ticker] = data
            if use_cache:
                save_data_cache(data, ticker, cache_dir)
            time.sleep(0.5)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        for ticker, df in data_dict.items():
            ticker_path = os.path.join(save_path, f"{ticker}.csv")
            df.to_csv(ticker_path, index=False)
    
    return data_dict


def get_market_indices() -> List[str]:
    return ['SPY', 'QQQ', 'DIA', 'IWM', 'VTI']


def collect_market_data(tickers: Optional[List[str]] = None,
                       sectors: bool = True,
                       indices: bool = True,
                       period: str = "5y") -> Dict[str, pd.DataFrame]:
    
    if tickers is None:
        tickers = []
    
    if sectors:
        sector_etfs = collect_sector_etfs()
        tickers.extend(sector_etfs)
    
    if indices:
        market_indices = get_market_indices()
        tickers.extend(market_indices)
    
    tickers = list(set(tickers))
    
    return collect_historical_data(tickers, period=period)

