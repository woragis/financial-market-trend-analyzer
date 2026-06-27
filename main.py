import pandas as pd
import os
from app.data_collection import collect_market_data, collect_historical_data
from app.data_preprocessing import preprocess_pipeline, combine_ticker_data, prepare_model_features
from app.statistical_analysis import perform_comprehensive_analysis, compare_multiple_assets
from app.correlation_analysis import analyze_sector_correlations, calculate_correlation_matrix
from app.predictive_models import find_best_model, prepare_training_data, get_feature_importance, save_model
from app.visualization import create_all_visualizations


def main():
    print("Starting Financial Market Trend Analyzer...")
    print("=" * 60)
    
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA']
    
    print("\n[1/7] Collecting market data...")
    data_dict = collect_historical_data(tickers, period="5y", use_cache=True)
    print(f"   Collected data for {len(data_dict)} tickers")
    
    print("\n[2/7] Preprocessing data...")
    processed_dict = preprocess_pipeline(data_dict, calculate_indicators=True, create_target=True, forecast_days=5)
    print(f"   Processed {len(processed_dict)} datasets")
    
    print("\n[3/7] Performing statistical analysis...")
    analysis_results = {}
    for ticker, df in list(processed_dict.items())[:3]:
        analysis = perform_comprehensive_analysis(df)
        analysis_results[ticker] = analysis
        print(f"   {ticker} - Sharpe Ratio: {analysis['descriptive_stats']['sharpe_ratio']:.2f}")
    
    comparison_df = compare_multiple_assets(processed_dict)
    os.makedirs('results/reports', exist_ok=True)
    comparison_df.to_csv('results/reports/statistical_comparison.csv', index=False)
    print("   Statistical comparison saved")
    
    print("\n[4/7] Analyzing sector correlations...")
    correlation_matrix = calculate_correlation_matrix(processed_dict)
    correlation_analysis = analyze_sector_correlations(processed_dict)
    
    strong_correlations = correlation_analysis['strong_correlations'][:10]
    print(f"   Found {len(strong_correlations)} strong correlations (|r| > 0.7)")
    for ticker1, ticker2, corr in strong_correlations[:5]:
        print(f"   {ticker1} - {ticker2}: {corr:.3f}")
    
    correlation_matrix.to_csv('results/reports/correlation_matrix.csv')
    print("   Correlation matrix saved")
    
    print("\n[5/7] Preparing model features...")
    combined_df = combine_ticker_data(processed_dict)
    feature_columns = [
        'Returns', 'Log_Returns', 'RSI', 'MACD', 'MACD_Signal',
        'BB_Position', 'ATR', 'Volatility', 'Momentum',
        'Price_vs_SMA20', 'Price_vs_SMA50', 'SMA20_vs_SMA50',
        'Volume_Ratio', 'High_Low_Range', 'Price_Position'
    ]
    
    feature_df = prepare_model_features(combined_df, feature_columns)
    print(f"   Prepared {len(feature_df)} samples with {len(feature_columns)} features")
    
    print("\n[6/7] Training predictive models...")
    X_train, X_test, y_train, y_test = prepare_training_data(
        feature_df, 
        feature_columns, 
        target_column='Trend_Target'
    )
    
    print(f"   Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    best_model_result = find_best_model(X_train, y_train, X_test, y_test, target_accuracy=0.72)
    
    print(f"\n   Best Model: {best_model_result['name']}")
    print(f"   Accuracy: {best_model_result['metrics']['accuracy']:.3f}")
    print(f"   Precision: {best_model_result['metrics']['precision']:.3f}")
    print(f"   Recall: {best_model_result['metrics']['recall']:.3f}")
    print(f"   F1-Score: {best_model_result['metrics']['f1_score']:.3f}")
    
    feature_importance = get_feature_importance(
        best_model_result['model'], 
        feature_columns,
        best_model_result['scaler']
    )
    
    if not feature_importance.empty:
        print(f"\n   Top 5 Features:")
        for idx, row in feature_importance.head(5).iterrows():
            print(f"   {row['Feature']}: {row['Importance']:.4f}")
    
    save_model(
        best_model_result['model'],
        best_model_result['scaler'],
        'best_trend_model'
    )
    print("   Model saved")
    
    print("\n[7/7] Generating visualizations...")
    create_all_visualizations(
        processed_dict,
        correlation_matrix=correlation_matrix,
        model_metrics=best_model_result['metrics'],
        feature_importance=feature_importance
    )
    print("   Visualizations saved to results/visualizations/")
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)
    
    print("\nKey Findings:")
    print(f"- Analyzed {len(data_dict)} tickers with 5+ years of data")
    print(f"- Identified {len(strong_correlations)} strong correlations")
    print(f"- Model accuracy: {best_model_result['metrics']['accuracy']:.1%}")
    print(f"- Best performing model: {best_model_result['name']}")
    
    if best_model_result['metrics']['accuracy'] >= 0.72:
        print("\n✓ Target accuracy of 72% achieved!")
    else:
        print(f"\n⚠ Model accuracy below target (72%). Current: {best_model_result['metrics']['accuracy']:.1%}")


if __name__ == '__main__':
    main()

