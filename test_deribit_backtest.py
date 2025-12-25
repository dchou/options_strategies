# backtest logic:
#   70% BTC buy-and-hold, 30% cash for options
#   Buys LEAPS calls (2-year) on 1%+ drops
#   Targets 0.6 delta strikes
#   Sells at 50% profit or expiration
#   Max 5 positions, FIFO if at capacity
# 
# ============================================================
# BACKTEST RESULTS - 2 years @ 2025/12/22
# ============================================================
# Initial Capital:     $100,000.00
# Final Portfolio:     $168,555.91
# Total Return:        68.56%
# BTC Buy & Hold:      $121,143.04
# Buy & Hold Return:   73.06%
# ============================================================
import asyncio
import aiohttp
import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import timedelta, datetime
import json
import matplotlib.pyplot as plt

# Deribit API endpoints
DERIBIT_API = "https://www.deribit.com/api/v2/public"


async def fetch_deribit_data(session, endpoint, params=None):
    """Helper to fetch data from Deribit API"""
    url = f"{DERIBIT_API}/{endpoint}"
    try:
        async with session.get(url, params=params) as response:
            data = await response.json()
            if 'result' in data:
                return data['result']
            else:
                print(f"Error fetching {endpoint}: {data}")
                return None
    except Exception as e:
        print(f"Exception fetching {endpoint}: {e}")
        return None

async def get_price_history(symbol, start_timestamp, end_timestamp, resolution='1D'):
    """Fetch BTC price history from Deribit"""
    async with aiohttp.ClientSession() as session:
        params = {
            'instrument_name': f'{symbol}-PERPETUAL', # 'BTC-PERPETUAL'
            'start_timestamp': start_timestamp,
            'end_timestamp': end_timestamp,
            'resolution': resolution
        }
        data = await fetch_deribit_data(session, 'get_tradingview_chart_data', params)
        
        if data and 'ticks' in data:
            df = pd.DataFrame({
                'date': pd.to_datetime(data['ticks'], unit='ms'),
                'Open': data['open'],
                'High': data['high'],
                'Low': data['low'],
                'Close': data['close'],
                'Volume': data.get('volume', [0] * len(data['ticks']))
            })
            df.set_index('date', inplace=True)
            return df
        return pd.DataFrame()

async def get_index_price(symbol, session):
    """Get current symbol index price"""
    data = await fetch_deribit_data(session, 'get_index_price', {'index_name': f'{symbol.lower()}_usd'}) # 'btc_usd'
    if data:
        return data['index_price']
    return None

async def get_available_options(session, currency='BTC', kind='option'):
    """Get list of available options"""
    params = {
        'currency': currency,
        'kind': kind
    }
    data = await fetch_deribit_data(session, 'get_instruments', params)
    return data if data else []

async def get_option_price(session, instrument_name):
    """Get option market data"""
    params = {'instrument_name': instrument_name}
    data = await fetch_deribit_data(session, 'get_order_book', params)
    if data and 'mark_price' in data:
        return {
            'mark_price': data['mark_price'],
            'underlying_price': data['underlying_price'],
            'mark_iv': data.get('mark_iv', None),
            'bid_price': data.get('best_bid_price', None),
            'ask_price': data.get('best_ask_price', None)
        }
    return None

async def load_symbol_history(symbol, duration_days=730):
    """Load symbol historical data"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=duration_days)
    
    start_ts = int(start_date.timestamp() * 1000)
    end_ts = int(end_date.timestamp() * 1000)
    
    print(f"Fetching BTC data from {start_date} to {end_date}")
    df = await get_price_history(symbol, start_ts, end_ts, resolution='1D')
    
    if df.empty:
        print("No data received from Deribit")
        return df
    
    # Calculate returns and volatility
    df['Return'] = df['Close'].pct_change()
    df['Drop'] = df['Return'] < -0.01  # Buy when return is less than 1%
    df['LogRet'] = np.log(df['Close'] / df['Close'].shift(1))
    df['HV'] = df['LogRet'].rolling(window=60).std() * np.sqrt(365)  # Annualized
    df = df.dropna()
    
    return df

async def main(symbol):
    # Load BTC historical data
    df = await load_symbol_history(symbol, duration_days=730)  # 2 years
    
    if df.empty:
        print(f"Failed to load {symbol} data")
        return
    
    print(f"Loaded {len(df)} days of {symbol} data")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Price range: ${df['Close'].min():.2f} to ${df['Close'].max():.2f}")
    
    # Parameters
    r = 0.03  # Risk-free rate
    T_initial = 2.0  # Initial time to expiration in years for LEAPS
    initial_capital = 100_000.0
    position_size = 0.05 * initial_capital  # 5% per position
    max_positions = 5
    
    # Initial allocations
    start_date = df.index[0]
    symbol_price_start = df.loc[start_date, 'Close']
    symbol_amount = (0.7 * initial_capital) / symbol_price_start  # Buy and hold 70% in BTC
    cash = 0.3 * initial_capital  # 30% cash for options
    
    # List to hold option positions
    options_positions = []
    
    # List to track daily portfolio value
    portfolio_history = pd.DataFrame(index=df.index, columns=['portfolio_value'])
    
    for date in df.index:
        S = df.loc[date, 'Close']
        sigma = df.loc[date, 'HV']
        
        if np.isnan(sigma):
            continue
        
        # 1. Update options and check for profit-taking sells or expirations
        to_sell_indices = []
        for i, pos in enumerate(options_positions):
            delta_days = (pos['exp_date'] - date).days
            T_rem = max(delta_days / 365.0, 0)
            
            current_premium, _ = bs_call_price_delta(S, pos['K'], T_rem, r, sigma)
            current_value = current_premium * pos['contracts']  # BTC options are sized in BTC
            
            if T_rem <= 0:
                # Expire: add intrinsic value
                intrinsic_value = max(S - pos['K'], 0) * pos['contracts']
                cash += intrinsic_value
                to_sell_indices.append(i)
                print(f"{date.date()} EXPIRE: {pos['contracts']:.4f} contracts, S=${S:.2f}, K=${pos['K']:.2f}, cost=${pos['buy_cost']:.2f}, value=${intrinsic_value:.2f}")
                continue
            
            profit = (current_value - pos['buy_cost']) / pos['buy_cost']
            if profit >= 0.5:
                # Sell at 50% profit
                cash += current_value
                to_sell_indices.append(i)
                print(f"{date.date()} SELL: {pos['contracts']:.4f} contracts at 50% profit, S=${S:.2f}, K=${pos['K']:.2f}, cost=${pos['buy_cost']:.2f}, value=${current_value:.2f}")
        
        # Remove sold/expired positions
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
                    current_value = current_premium * pos['contracts']
                    cash += current_value
                    print(f"{date.date()} FORCE SELL: {pos['contracts']:.4f} contracts, S=${S:.2f}, K=${pos['K']:.2f}, cost=${pos['buy_cost']:.2f}, value=${current_value:.2f}")
                buy_triggered = True
            elif len(options_positions) < max_positions and cash >= position_size:
                buy_triggered = True
            
            if buy_triggered and cash >= position_size:
                # Buy new LEAPS Call
                K = find_strike_by_delta(S, T_initial, r, sigma, target_delta=0.6)
                buy_premium, delta = bs_call_price_delta(S, K, T_initial, r, sigma)
                contracts = position_size / buy_premium  # BTC options are priced in USD
                actual_cost = contracts * buy_premium
                cash -= actual_cost
                exp_date = date + timedelta(days=int(365 * T_initial))
                options_positions.append({
                    'buy_date': date,
                    'K': K,
                    'buy_premium': buy_premium,
                    'contracts': contracts,
                    'exp_date': exp_date,
                    'buy_cost': actual_cost
                })
                print(f"{date.date()} BUY: {contracts:.4f} contracts, S=${S:.2f}, K=${K:.2f}, premium=${buy_premium:.2f}, cost=${actual_cost:.2f}, delta={delta:.3f}")
        
        # 3. Compute total portfolio value
        symbol_value = symbol_amount * S
        options_value = 0.0
        for pos in options_positions:
            delta_days = (pos['exp_date'] - date).days
            T_rem = max(delta_days / 365.0, 0)
            current_premium, _ = bs_call_price_delta(S, pos['K'], T_rem, r, sigma)
            options_value += current_premium * pos['contracts']
        
        total_value = symbol_value + options_value + cash
        portfolio_history.loc[date, 'portfolio_value'] = total_value
    
    # Calculate results
    portfolio_history['portfolio_value'] = pd.to_numeric(portfolio_history['portfolio_value'])
    final_value = portfolio_history['portfolio_value'].iloc[-1]
    total_return = (final_value - initial_capital) / initial_capital * 100
    
    print("\n" + "="*60)
    print(f"BACKTEST RESULTS")
    print("="*60)
    print(f"Initial Capital:     ${initial_capital:,.2f}")
    print(f"Final Portfolio:     ${final_value:,.2f}")
    print(f"Total Return:        {total_return:.2f}%")
    print(f"{symbol} Buy & Hold:      ${symbol_amount * df['Close'].iloc[-1]:,.2f}")
    print(f"Buy & Hold Return:   {(df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100:.2f}%")
    print("="*60)
    
    # Save results
    portfolio_history.to_csv(f'../{symbol.lower()}_options_backtest_results.csv')
    print(f"\nResults saved to '../{symbol.lower()}_options_backtest_results.csv'")
    
    return portfolio_history

if __name__ == "__main__":
    symbol = "BTC"
    symbol = "ETH"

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