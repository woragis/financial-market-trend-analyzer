# Quick Start Guide

## Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Configure API keys (optional):**
   - Create `config/api_keys.json`
   - Add Alpha Vantage API key if using:
   ```json
   {
     "alpha_vantage": "YOUR_API_KEY_HERE"
   }
   ```
   - Note: Yahoo Finance (yfinance) does not require an API key

## Running the Analysis

### Data Collection

**Collect historical data:**
```bash
python src/data_collection.py
```

Or specify tickers and period:
```python
from src.data_collection import collect_historical_data

tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
data = collect_historical_data(tickers, period="5y")
```

### Run Complete Analysis

**Execute full pipeline:**
```bash
python main.py
```

This will:
1. Collect/load market data
2. Preprocess and clean data
3. Perform statistical analysis
4. Analyze sector correlations
5. Train predictive models
6. Generate forecasts
7. Create visualizations
8. Generate reports

## Output Files

- **Processed data:** `data/processed/`
- **Trained models:** `models/saved_models/`
- **Forecasts:** `results/forecasts/`
- **Visualizations:** `results/visualizations/*.png`
- **Reports:** `results/reports/`

## Project Structure

```
financial-market-trend-analyzer/
├── src/                    # Core modules
│   ├── data_collection.py
│   ├── data_preprocessing.py
│   ├── statistical_analysis.py
│   ├── correlation_analysis.py
│   ├── predictive_models.py
│   └── visualization.py
├── data/
│   ├── raw/               # Raw API data
│   ├── processed/         # Processed data
│   └── historical/        # Historical cache
├── models/
│   └── saved_models/      # Trained models
├── results/
│   ├── visualizations/    # Generated charts
│   ├── reports/           # Analysis reports
│   └── forecasts/         # Prediction outputs
├── config/                # Configuration files
├── notebooks/             # Jupyter notebooks
└── main.py               # Main entry point
```

## Using Individual Modules

You can also use the modules independently:

```python
from src.data_collection import collect_historical_data
from src.data_preprocessing import preprocess_data
from src.correlation_analysis import analyze_sector_correlations
from src.predictive_models import train_trend_model

data = collect_historical_data(['AAPL', 'MSFT'], period="5y")
processed = preprocess_data(data)
correlations = analyze_sector_correlations(processed)
model = train_trend_model(processed)
predictions = model.predict(test_data)
```

## Example: Quick Analysis

```python
import yfinance as yf
from src.data_preprocessing import calculate_returns, calculate_indicators
from src.correlation_analysis import correlation_matrix
from src.predictive_models import train_model

ticker = yf.Ticker("AAPL")
data = ticker.history(period="5y")

returns = calculate_returns(data)
indicators = calculate_indicators(data)
features = combine_features(returns, indicators)

correlations = correlation_matrix(features)
model = train_model(features, target='trend')
predictions = model.predict(test_features)
```

## Data Requirements

**Input Data Format:**
- CSV files with columns: Date, Open, High, Low, Close, Volume
- Or use API directly (yfinance, Alpha Vantage)

**Recommended Tickers:**
- Individual stocks: AAPL, MSFT, GOOGL, AMZN, TSLA
- Sector ETFs: XLK, XLV, XLF, XLE, XLI
- Market indices: SPY, QQQ, DIA

## Model Configuration

**Default Settings:**
- Forecast horizon: 1-5 days
- Target accuracy: 72%
- Training period: 5+ years
- Validation: 20% holdout

**Customization:**
Edit `config/model_config.json` to adjust:
- Model parameters
- Feature selection
- Forecast horizon
- Evaluation metrics

## Troubleshooting

**API Rate Limits:**
- Yahoo Finance: Generally no limits for historical data
- Alpha Vantage: 5 calls/minute, 500 calls/day (free tier)
- Solution: Implement caching and rate limiting

**Missing Data:**
- Market holidays will have gaps
- Use forward fill or interpolation
- Check data quality before analysis

**Model Performance:**
- If accuracy below target, try:
  - More features
  - Different model architectures
  - Ensemble methods
  - Feature engineering iteration

## Next Steps

1. Review [PROJECT_PLAN.md](PROJECT_PLAN.md) for detailed roadmap
2. Read [METHODOLOGY.md](METHODOLOGY.md) for technical details
3. Check [DATA_ANALYSIS.md](DATA_ANALYSIS.md) for analysis framework
4. Explore Jupyter notebooks in `notebooks/` directory

