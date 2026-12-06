"""
Returns Computation Engine
Inputs:
- pd.Dataframe (wide format)
- Date (df index), A_Weight, B_Weight, A_Return, B_Return
- Weights, Returns are in decimals, not percentage
- Date is in YYYY-MM-DD
- On rebalance dates: constituent weights are material; else weight = NaN

Processing:
- compute portfolio daily returns & drifting weights iteratively
- for each day, compute portfolio returns as dot product of weights * returns
- calculate drifting weight as ( Weight * (1 + Asset Return) )  /  (1 + Portfolio Return)
- use drifting weight as the 't + 1' start of day weights, imputed in the dataframe 't + 1' index

Output:
- pd.Dataframe (wide format)
- Date, A_Weight, B_Weight, A_Return, B_Return, **portfolio_daily_return
- no NaN values
"""

import pandas as pd
import numpy as np

def get_drifting_weights_portfolio_returns(weights_returns_df : pd.DataFrame) -> pd.DataFrame:
    # get a list of weight column names
    weight_cols = [col for col in weights_returns_df.columns if "_Weight" in col]

    # get a list of return column names
    return_cols = [col for col in weights_returns_df.columns if "_Weight" in col]

    # Row by Row Drifting Weights Calculation Loop
    # We track current weights in a moving numpy array for performance
    current_weights = weights_returns_df[weight_cols].iloc[0].values.copy()

    for i in range(len(weights_returns_df)):
    # If it's a new rebalancing date in data, pull the fresh target weights
    # Otherwise, use drifted weights calculated from previous row's end
        if i > 0:
            # If it's a new rebalancing date in data, pull the fresh target weights
            original_target = weights_returns_df[weight_cols].iloc[i].values
            if not np.all(np.isnan(original_target)):
                current_weights = original_target

        # Get today's asset returns
        current_returns = weights_returns_df[return_cols].iloc[i].values

        # Compute portfolio daily return as the SUMPRODUCT of weights and returns
        portfolio_daily_return = np.sum(current_weights * current_returns)

        # Replace the portfolio daily return value in the current row 
        weights_returns_df.at[weights_returns_df.index[i], 'portfolio_daily_return'] = portfolio_daily_return

        # Calculate drifting weights after the end of today
        # ( Weight * (1 + Asset Return) )  /  (1 + Portfolio Return)
        drifted_weights = (current_weights * (1 + current_returns)) / (1 + portfolio_daily_return)

        # Overwrite the weights columns to see the drift update dynamically
        weights_returns_df.iloc[i, weights_returns_df.columns.get_indexer(weight_cols)] = current_weights

        # Set drifted weights as tomorrow's starting weights
        current_weights = drifted_weights

    return weights_returns_df