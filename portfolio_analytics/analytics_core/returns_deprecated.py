"""
Returns Computation Engine
Inputs:
- pd.Dataframe (long format): as_of_date, bbg_ticker, full_ticker_name, portfolio_drifting_weight

Processing:
- checks through the bbg tickers, calls the yfinance api to pull the daily total returns 
for each unique ticker
- for each day, compute dot product between portfolio weights and daily returns 

Output:
- pd.Dataframe (long format): as_of_date, portfolio daily total return
"""

import pandas as pd
import yfinance as yf 

# Get ticker daily total returns based on portfolio constituents
def get_ticker_total_returns(portfolio_weights: pd.DataFrame) -> pd.DataFrame:
    # Get unique tickers from input portfolio weights dataframe
    tickers = portfolio_weights['bbg_ticker'].unique().tolist()

    # get earliest and latest as_of_dates
    earliest_port_date = portfolio_weights['as_of_date'].min()
    latest_port_date = portfolio_weights['as_of_date'].max()

    # Download raw price data from yfinance
    data = yf.download(tickers, start=earliest_port_date, end=latest_port_date, auto_adjust=False)

    # Calculate Total Returns using 'Adj Close'
    total_returns = data["Adj Close"].pct_change().dropna()
    total_returns = total_returns.reset_index()
    total_returns.columns.name = None
    print("--- DAILY TOTAL RETURNS ---")
    print(total_returns)
    return total_returns

# Sum product between portfolio weights and returns time series
def sum_product_weights_returns(portfolio_weights: pd.DataFrame, total_returns: pd.DataFrame) -> pd.DataFrame:
    # Pivot weights to wide format
    weights_wide = portfolio_weights.pivot(
    columns = "bbg_ticker",
    index = "as_of_date",
    values = "portfolio_weight"
    ).sort_index()

    # Prepare returns dataframe
    daily_returns_wide = total_returns.set_index("Date").sort_index()

    # Ensure date index is datetime object on both dataframes
    weights_wide.index = pd.to_datetime(weights_wide.index)
    daily_returns_wide.index = pd.to_datetime(daily_returns_wide.index)

    # Find common dates and common tickers
    common_dates = weights_wide.index.intersection(daily_returns_wide.index)
    common_tickers = weights_wide.columns.intersection(daily_returns_wide.columns)

    # Ensure weights dataframe aligned with returns dataframe
    weights_aligned = weights_wide.loc[common_dates, common_tickers]
    returns_aligned = daily_returns_wide.loc[common_dates, common_tickers]

    portfolio_daily_returns = (weights_aligned * returns_aligned).sum(axis=1)

    portfolio_daily_returns = portfolio_daily_returns.to_frame(name='portfolio_daily_returns').reset_index(names='date')
    return portfolio_daily_returns

def get_daily_returns(portfolio_weights: pd.DataFrame) -> pd.DataFrame:
    total_returns = get_ticker_total_returns(portfolio_weights)
    portfolio_daily_returns = sum_product_weights_returns(portfolio_weights, total_returns)
    return portfolio_daily_returns