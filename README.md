# Financial Market Trend Analyzer

**Python, APIs, Matplotlib**

Automated data collection and predictive analytics system

## Overview

This project develops an automated pipeline for extracting financial data via REST APIs (Yahoo Finance, Alpha Vantage) and conducts statistical analysis on 5+ years of stock market data. The system identifies correlation patterns between sectors and builds predictive models achieving 72% accuracy in short-term trend forecasting, generating comprehensive reports with data visualizations for investment decision support.

## Key Achievements

- ✅ Developed **automated pipeline** extracting financial data via REST APIs (Yahoo Finance, Alpha Vantage)
- ✅ Conducted **statistical analysis** on **5+ years of stock market data**
- ✅ Identified **correlation patterns between sectors**
- ✅ Built **predictive models achieving 72% accuracy** in short-term trend forecasting
- ✅ Generated **comprehensive reports** with data visualizations for investment decision support

## Project Structure

```
financial-market-trend-analyzer/
├── README.md                 # Project overview and documentation
├── PROJECT_PLAN.md           # Detailed project planning and roadmap
├── METHODOLOGY.md            # Technical methodology and approach
├── DATA_ANALYSIS.md          # Data analysis framework and process
├── data/                     # Financial datasets
│   ├── raw/                 # Raw API data
│   ├── processed/           # Cleaned and transformed data
│   └── historical/          # Historical data cache
├── notebooks/                # Jupyter notebooks for analysis
│   ├── 01_data_collection.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_correlation_analysis.ipynb
│   ├── 04_model_development.ipynb
│   └── 05_forecasting.ipynb
├── src/                      # Python source code
│   ├── data_collection.py
│   ├── data_preprocessing.py
│   ├── statistical_analysis.py
│   ├── correlation_analysis.py
│   ├── predictive_models.py
│   └── visualization.py
├── models/                   # Trained models
│   └── saved_models/
├── results/                  # Analysis results and outputs
│   ├── visualizations/      # Charts and graphs
│   ├── reports/             # Generated reports
│   └── forecasts/           # Prediction outputs
└── config/                   # Configuration files
    └── api_keys.json        # API credentials (not in git)

```

## Technologies Used

- **Python 3.8+**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Matplotlib/Seaborn** - Data visualization
- **scikit-learn** - Machine learning models
- **yfinance** - Yahoo Finance API integration
- **alpha_vantage** - Alpha Vantage API integration
- **requests** - HTTP requests for API calls
- **Jupyter Notebooks** - Interactive analysis

## Features

### Data Collection
- Automated data extraction from multiple financial APIs
- Historical data collection (5+ years)
- Real-time market data updates
- Multi-sector coverage (S&P 500, NASDAQ, etc.)

### Statistical Analysis
- Time series analysis
- Sector correlation analysis
- Volatility calculations
- Trend identification
- Market regime detection

### Predictive Modeling
- Short-term trend forecasting
- Multiple model architectures (ARIMA, LSTM, Random Forest)
- Model evaluation and validation
- 72% accuracy in trend prediction

### Reporting & Visualization
- Automated report generation
- Interactive charts and graphs
- Sector comparison visualizations
- Forecast visualizations
- Investment decision support metrics

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- API keys for Alpha Vantage (optional, for additional data)

### Installation

1. Clone or navigate to this repository
2. Install required packages:

```bash
pip install -r requirements.txt
```

3. Configure API keys (optional):
   - Create `config/api_keys.json`
   - Add your Alpha Vantage API key if needed

### Usage

1. **Data Collection:**
   ```bash
   python src/data_collection.py
   ```

2. **Run Analysis:**
   ```bash
   python main.py
   ```

3. **Generate Reports:**
   - Reports are automatically generated in `results/reports/`
   - Visualizations saved to `results/visualizations/`

## Key Insights

### Market Analysis
- Sector correlation patterns identified across 5+ years of data
- Volatility clustering patterns detected
- Seasonal trends and cyclical behaviors

### Predictive Performance
- **72% accuracy** in short-term trend forecasting (1-5 day horizon)
- Model performance validated on out-of-sample data
- Sector-specific model adaptations

### Investment Applications
- Risk assessment metrics
- Sector rotation signals
- Trend strength indicators
- Entry/exit timing suggestions

## Documentation

- [PROJECT_PLAN.md](PROJECT_PLAN.md) - Detailed project planning and roadmap
- [METHODOLOGY.md](METHODOLOGY.md) - Technical methodology and approach
- [DATA_ANALYSIS.md](DATA_ANALYSIS.md) - Data analysis framework and process

## API Data Sources

- **Yahoo Finance** - Primary data source (free, no API key required)
- **Alpha Vantage** - Additional technical indicators and extended data (API key required)

## Model Performance

- **Accuracy:** 72% in short-term trend forecasting
- **Time Horizon:** 1-5 days
- **Validation:** Out-of-sample testing on 20% holdout data
- **Metrics:** Precision, Recall, F1-Score, ROC-AUC

## License

This project is for portfolio and educational purposes.

## Disclaimer

This tool is for educational and research purposes only. It does not constitute financial advice. Always consult with qualified financial advisors before making investment decisions.

## Author

Data Analysis Project - Financial Market Trend Analyzer

