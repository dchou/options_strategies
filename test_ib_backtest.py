# https://www.youtube.com/watch?v=upQGhYjzAyk
# 10万变970万！顶住了3次熊市，不用选股， 只玩QQQ的最强懒人策略！
# code generated bt grok

import asyncio, os
import pandas as pd
import numpy as np
from scipy.stats import norm
from ib_async import IB, Stock, util
from datetime import timedelta, datetime
import matplotlib.pyplot as plt
from src.utils import (
    Volatility, get_strike, find_strike_by_delta, fetch_ib_data, find_strike_by_delta,
    bs_call_price, bs_call_price_delta, bs_call_price_greeks,
    bs_put_price, bs_put_price_delta, bs_put_price_greeks
)

IBGW_HOST='127.0.0.1'
IBGW_PORT=4002
IBGW_CLIENT_ID=19

async def load_ibkr_history(
    symbol: str,
    exchange: str = "SMART",
    currency: str = "USD",
    primary_exchange: str = "NASDAQ",
    duration: str = "30 Y",
    bar_size: str = "1 day",
):
    parquet_filename = f'../{symbol}_{duration}_{bar_size}.parquet'.replace(' ','')
    
    # re-use IB bars 
    if os.path.exists(parquet_filename):
        print(f"Re-use IB bars from file - {parquet_filename}")
        df = pd.read_parquet(parquet_filename)
    else:    
        ib = IB()

        await ib.connectAsync(IBGW_HOST, IBGW_PORT, clientId=IBGW_CLIENT_ID)  
        # 7497 = TWS paper, 4002/4001 for IB Gateway REST setups

        contract = Stock(
            symbol=symbol,
            exchange=exchange,
            currency=currency,
            primaryExchange=primary_exchange,
        )
        await ib.qualifyContractsAsync(contract)

        bars = await ib.reqHistoricalDataAsync(
            contract,
            endDateTime="",
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow="ADJUSTED_LAST",
            useRTH=True,
            formatDate=1,
        )
        df = util.df(bars)
        ib.disconnect()
        print(f"Write IB bars to file for re-use - {parquet_filename}")
        df.to_parquet(parquet_filename)
        
    # Normalize to match yfinance-style DataFrame
    df.set_index("date", inplace=True)
    df.index = pd.to_datetime(df.index)
    df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        },
        inplace=True,
    )

    return df
    #               Open    High     Low   Close      Volume     average  barCount
    # date                                                                        
    # 2023-12-21  402.92  403.99  400.36  403.62  33331356.0  402.299315    202040
    # 2023-12-22  404.84  405.80  402.34  404.23  23440202.0  404.508619    133873
    # 2023-12-26  405.09  407.38  404.99  406.70  14960413.0  406.189084     79128
    # 2023-12-27  406.99  407.82  406.12  407.53  22745105.0  406.951497    137005
    # 2023-12-28  408.69  408.94  406.98  407.33  17897823.0  407.874505     98236

async def main(symbol="QQQ"):
    # Download symbol historical data or read from cache file
    df = await load_ibkr_history(
        symbol=symbol,
        duration="2 Y", # "30 Y"
        bar_size="1 day",
    )

    df['Return'] = df['Close'].pct_change()
    df['Drop'] = df['Return'] < -0.01          # buy when return is less than 1%
    df['LogRet'] = np.log(df['Close'] / df['Close'].shift(1))
    df['HV'] = df['LogRet'].rolling(window=60).std() * np.sqrt(252)
    df = df.dropna()

    # Parameters
    r = 0.03  # Risk-free rate (constant approximation)
    T_initial = 2.0  # Initial time to expiration in years for LEAPS
    initial_capital = 100000.0
    position_size = 0.05 * initial_capital  # 5% per position
    max_positions = 5

    # Initial allocations
    start_date = df.index[0]
    symbol_price_start = df.loc[start_date, 'Close']
    symbol_amount = (0.7 * initial_capital) / symbol_price_start  # Buy and hold 70% in QQQ
    cash = 0.3 * initial_capital  # 30% cash for options and buffer

    # List to hold option positions
    options_positions = []  # Each: {'buy_date': pd.Timestamp, 'K': float, 'buy_premium': float, 'contracts': float, 'exp_date': pd.Timestamp, 'buy_cost': float}

    # List to track daily portfolio value
    portfolio_history = pd.DataFrame(index=df.index, columns=['portfolio_value'])

    for date in df.index:
        S = df.loc[date, 'Close']
        sigma = df.loc[date, 'HV']
        
        # Skip if sigma is NaN (shouldn't happen after dropna)
        if np.isnan(sigma):
            continue
        
        # 1. Update options and check for profit-taking sells or expirations
        to_sell_indices = []
        for i, pos in enumerate(options_positions):
            delta_days = (pos['exp_date'] - date).days
            T_rem = max(delta_days / 365.0, 0)
            
            current_premium, _ = bs_call_price_delta(S, pos['K'], T_rem, r, sigma)
            current_value = current_premium * 100 * pos['contracts']
            
            if T_rem <= 0: #TODO: T_rem < 0.75 ????
                # Expire: add intrinsic value
                intrinsic_value = max(S - pos['K'], 0) * 100 * pos['contracts']
                cash += intrinsic_value
                to_sell_indices.append(i)
                print(f"{date} expire sell {pos['contracts']} contracts with S={S} K={pos['K']} buy_premium={pos['buy_premium']} buy_cost={pos['buy_cost']}, sell_value={intrinsic_value}")
                continue
            
            profit = (current_value - pos['buy_cost']) / pos['buy_cost']
            if profit >= 0.5:
                # Sell at 50% profit
                cash += current_value
                to_sell_indices.append(i)
                print(f"{date} sell {pos['contracts']} contracts with S={S} K={pos['K']} buy_premium={pos['buy_premium']} buy_cost={pos['buy_cost']}, sell_value={current_value}")
        
        # Remove sold/expired positions (reverse order)
        for i in sorted(to_sell_indices, reverse=True):
            del options_positions[i]
        
        # 2. Check for buy signal
        is_drop = df.loc[date, 'Drop']
        if is_drop:
            buy_triggered = False
            if len(options_positions) == max_positions:
                # Force sell oldest (FIFO)
                if options_positions:
                    pos = options_positions.pop(0)
                    delta_days = (pos['exp_date'] - date).days
                    T_rem = max(delta_days / 365.0, 0)
                    current_premium, _ = bs_call_price_delta(S, pos['K'], T_rem, r, sigma)
                    current_value = current_premium * 100 * pos['contracts']
                    cash += current_value
                    print(f"{date} force sell {pos['contracts']} contracts with S={S} K={pos['K']} buy_premium={pos['buy_premium']} buy_cost={pos['buy_cost']}, sell_value={current_value}")
                    
                buy_triggered = True
            elif len(options_positions) < max_positions and cash >= position_size:
                buy_triggered = True
            
            if buy_triggered and cash >= position_size:
                # Buy new LEAPS Call
                K = find_strike_by_delta(S, T_initial, r, sigma, target_delta=0.6)
                buy_premium, delta = bs_call_price_delta(S, K, T_initial, r, sigma)
                contracts = position_size / (buy_premium * 100)
                actual_cost = contracts * buy_premium * 100
                cash -= actual_cost
                exp_date = date + timedelta(days=365 * 2)
                options_positions.append({
                    'buy_date': date,
                    'K': K,
                    'buy_premium': buy_premium,
                    'contracts': contracts,
                    'exp_date': exp_date,
                    'buy_cost': actual_cost
                })
                print(f"{date} buy  {contracts} contracts with S={S} K={K} buy_premium={buy_premium} buy_cost={actual_cost}")
        
        # 3. Compute total portfolio value
        symbol_value = symbol_amount * S
        options_value = 0.0
        for pos in options_positions:
            delta_days = (pos['exp_date'] - date).days
            T_rem = max(delta_days / 365.0, 0)
            current_premium, _ = bs_call_price_delta(S, pos['K'], T_rem, r, sigma)
            options_value += current_premium * 100 * pos['contracts']
        total_value = symbol_value + options_value + cash
        portfolio_history.loc[date, 'portfolio_value'] = total_value
        print(f"{date} portfolio_value={total_value}")

    # Print final value
    final_value = portfolio_history['portfolio_value'].iloc[-1]
    total_return = (final_value - initial_capital) / initial_capital * 100

    print(f"Final portfolio value: ${final_value:,.2f}")
    print("\n" + "="*60)
    print(f"BACKTEST RESULTS")
    print("="*60)
    print(f"Initial Capital:     ${initial_capital:,.2f}")
    print(f"Final Portfolio:     ${final_value:,.2f}")
    print(f"Total Return:        {total_return:.2f}%")
    print(f"{symbol} Buy & Hold:      ${symbol_amount * df['Close'].iloc[-1]:,.2f}")
    print(f"Buy & Hold Return:   {(df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100:.2f}%")
    print("="*60)

    return portfolio_history

if __name__ == "__main__":
    symbol = "QQQ"
    portfolio_history = asyncio.run(main(symbol))
    
    # Optional: Plot results
    try:
        portfolio_history['portfolio_value'].plot(figsize=(12, 6), title='BTC Options Strategy Portfolio Value')
        plt.ylabel('Portfolio Value ($)')
        plt.xlabel('Date')
        plt.grid(True)
        plt.savefig(f'../{symbol.lower()}_options_backtest_chart.png')
        print(f"Chart saved to '../{symbol.lower()}_options_backtest_chart.png'")
    except ImportError:
        print("Install matplotlib to generate charts: pip install matplotlib")

    
