import pandas as pd
import pytest

from portfolio_analytics.analytics_core.returns_deprecated import sum_product_weights_returns

# Fixtures
@pytest.fixture
def sample_portfolio_weights():
    """
    Synthetic portfolio weights for two dates.

    2024-01-02:
        AAPL = 50%
        MSFT = 30%
        NVDA = 20%

    2024-01-03:
        AAPL = 40%
        MSFT = 40%
        NVDA = 20%
    """

    return pd.DataFrame({
        "as_of_date": [
            "2024-01-02",
            "2024-01-02",
            "2024-01-02",
            "2024-01-03",
            "2024-01-03",
            "2024-01-03",
        ],

        "bbg_ticker": [
            "AAPL",
            "MSFT",
            "NVDA",
            "AAPL",
            "MSFT",
            "NVDA",
        ],

        "full_ticker_name": [
            "Apple Inc.",
            "Microsoft Corp.",
            "NVIDIA Corp.",
            "Apple Inc.",
            "Microsoft Corp.",
            "NVIDIA Corp.",
        ],

        "portfolio_weight": [
            0.50,
            0.30,
            0.20,
            0.40,
            0.40,
            0.20,
        ]
    })


@pytest.fixture
def sample_total_returns():
    """
    Synthetic daily total returns.

    2024-01-02:
        AAPL = 1%
        MSFT = 2%
        NVDA = -1%

    2024-01-03:
        AAPL = 2%
        MSFT = -1%
        NVDA = 3%
    """

    return pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-02",
            "2024-01-03",
        ]),

        "AAPL": [
            0.01,
            0.02,
        ],

        "MSFT": [
            0.02,
            -0.01,
        ],

        "NVDA": [
            -0.01,
            0.03,
        ]
    })

# Core calculation tests

def test_portfolio_daily_returns_calculation(
    sample_portfolio_weights,
    sample_total_returns
):
    """
    Test that portfolio returns are calculated correctly.

    2024-01-02:
        0.50(0.01)
        + 0.30(0.02)
        + 0.20(-0.01)
        = 0.009

    2024-01-03:
        0.40(0.02)
        + 0.40(-0.01)
        + 0.20(0.03)
        = 0.010
    """

    result = sum_product_weights_returns(
        sample_portfolio_weights,
        sample_total_returns
    )

    expected = pd.DataFrame({
        "date": pd.to_datetime([
            "2024-01-02",
            "2024-01-03",
        ]),

        "portfolio_daily_returns": [
            0.009,
            0.010,
        ]
    })

    pd.testing.assert_frame_equal(
        result,
        expected,
        check_exact=False,
        rtol=1e-10
    )


def test_ticker_column_order_does_not_matter(
    sample_portfolio_weights
):
    """
    Test that ticker ordering in the returns dataframe
    does not affect the result.

    This is important because pandas should align the
    tickers by their column names rather than position.
    """

    total_returns_different_order = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-02",
            "2024-01-03",
        ]),

        # Deliberately different order
        "NVDA": [
            -0.01,
            0.03,
        ],

        "AAPL": [
            0.01,
            0.02,
        ],

        "MSFT": [
            0.02,
            -0.01,
        ]
    })

    result = sum_product_weights_returns(
        sample_portfolio_weights,
        total_returns_different_order
    )

    assert result.loc[
        0,
        "portfolio_daily_returns"
    ] == pytest.approx(0.009)

    assert result.loc[
        1,
        "portfolio_daily_returns"
    ] == pytest.approx(0.010)


def test_result_has_expected_columns(
    sample_portfolio_weights,
    sample_total_returns
):
    """
    Test the output schema of the returns engine.
    """

    result = sum_product_weights_returns(
        sample_portfolio_weights,
        sample_total_returns
    )

    assert list(result.columns) == [
        "date",
        "portfolio_daily_returns"
    ]


def test_result_has_one_row_per_date(
    sample_portfolio_weights,
    sample_total_returns
):
    """
    The final portfolio returns dataframe should contain
    exactly one portfolio return for every common date.
    """

    result = sum_product_weights_returns(
        sample_portfolio_weights,
        sample_total_returns
    )

    assert len(result) == 2

    assert result["date"].nunique() == 2


# Date alignment tests

def test_only_common_dates_are_used(
    sample_portfolio_weights
):
    """
    Portfolio weights exist for Jan 2 and Jan 3,
    but returns only exist for Jan 3.

    Only Jan 3 should appear in the output.
    """

    total_returns = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-03",
            "2024-01-04",
        ]),

        "AAPL": [
            0.02,
            0.01,
        ],

        "MSFT": [
            -0.01,
            0.01,
        ],

        "NVDA": [
            0.03,
            0.01,
        ]
    })

    result = sum_product_weights_returns(
        sample_portfolio_weights,
        total_returns
    )

    assert len(result) == 1

    assert result.loc[
        0,
        "date"
    ] == pd.Timestamp("2024-01-03")

    assert result.loc[
        0,
        "portfolio_daily_returns"
    ] == pytest.approx(0.010)


# Ticker alignment tests

def test_only_common_tickers_are_used():
    """
    Test behaviour when the portfolio contains a ticker
    that does not exist in the returns dataframe.

    Only tickers present in both dataframes should be used.
    """

    portfolio_weights = pd.DataFrame({
        "as_of_date": [
            "2024-01-02",
            "2024-01-02",
            "2024-01-02",
        ],

        "bbg_ticker": [
            "AAPL",
            "MSFT",
            "NVDA",
        ],

        "full_ticker_name": [
            "Apple Inc.",
            "Microsoft Corp.",
            "NVIDIA Corp.",
        ],

        "portfolio_weight": [
            0.50,
            0.30,
            0.20,
        ]
    })

    # NVDA deliberately missing
    total_returns = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-02",
        ]),

        "AAPL": [
            0.01,
        ],

        "MSFT": [
            0.02,
        ]
    })

    result = sum_product_weights_returns(
        portfolio_weights,
        total_returns
    )

    # Only:
    # 0.50 * 0.01
    # + 0.30 * 0.02
    #
    # = 0.011

    assert result.loc[
        0,
        "portfolio_daily_returns"
    ] == pytest.approx(0.011)


# Basic numerical edge cases
def test_zero_asset_returns_produce_zero_portfolio_return():
    """
    If every asset has a zero return,
    the portfolio return should also be zero.
    """

    portfolio_weights = pd.DataFrame({
        "as_of_date": [
            "2024-01-02",
            "2024-01-02",
            "2024-01-02",
        ],

        "bbg_ticker": [
            "AAPL",
            "MSFT",
            "NVDA",
        ],

        "full_ticker_name": [
            "Apple Inc.",
            "Microsoft Corp.",
            "NVIDIA Corp.",
        ],

        "portfolio_weight": [
            0.50,
            0.30,
            0.20,
        ]
    })

    total_returns = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-02",
        ]),

        "AAPL": [
            0.0,
        ],

        "MSFT": [
            0.0,
        ],

        "NVDA": [
            0.0,
        ]
    })

    result = sum_product_weights_returns(
        portfolio_weights,
        total_returns
    )

    assert result.loc[
        0,
        "portfolio_daily_returns"
    ] == pytest.approx(0.0)


def test_single_asset_portfolio():
    """
    For a portfolio with one asset at 100% weight,
    the portfolio return should equal the asset return.
    """

    portfolio_weights = pd.DataFrame({
        "as_of_date": [
            "2024-01-02",
        ],

        "bbg_ticker": [
            "AAPL",
        ],

        "full_ticker_name": [
            "Apple Inc.",
        ],

        "portfolio_weight": [
            1.0,
        ]
    })

    total_returns = pd.DataFrame({
        "Date": pd.to_datetime([
            "2024-01-02",
        ]),

        "AAPL": [
            0.025,
        ]
    })

    result = sum_product_weights_returns(
        portfolio_weights,
        total_returns
    )

    assert result.loc[
        0,
        "portfolio_daily_returns"
    ] == pytest.approx(0.025)