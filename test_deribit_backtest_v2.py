# No call options found expiring on 10DEC27
# 2025-12-10 BUY FAILED: No suitable option found for target delta 0.6
# No call options found expiring on 12DEC27
# 2025-12-12 BUY FAILED: No suitable option found for target delta 0.6
# No call options found expiring on 15DEC27
# 2025-12-15 BUY FAILED: No suitable option found for target delta 0.6
# 
# ============================================================
# BACKTEST RESULTS
# ============================================================
# Initial Capital:     $100,000.00
# Final Portfolio:     $172,931.98
# Total Return:        72.93%
# BTC Buy & Hold:      $145,697.37
# Buy & Hold Return:   108.14%
# ============================================================

# The key changes I made:
# 1. Replaced bs_call_price_delta() with get_option_value_by_strike() - This fetches real market prices and Greeks from Deribit for specific options
# 2. Replaced find_strike_by_delta() with find_option_by_delta() - This searches through all available options on Deribit to find the one with a delta closest to your target (0.6)
# 3. Uses real market data:
#   * mark_price - Deribit's fair value for the option
#   * greeks.delta - Actual delta from the exchange
#   * Real instrument names like BTC-1JAN25-50000-C
# 4. Added fallback logic - If market data is unavailable for historical dates, it falls back to intrinsic value calculation
# 
# Important Note: 
#   This approach works best for live trading or recent backtests where Deribit 
#   has market data available. 
#   For historical backtests going back 2 years, Deribit may not have 
#   option price history for expired contracts, so you might get limited results. 
#
#   The original Black-Scholes approach is actually more suitable for pure historical backtesting, 
#   while this Deribit approach is better for forward-looking strategies and live execution.
import asyncio
import aiohttp
import pandas as pd
import numpy as np
from datetime import timedelta, datetime
import json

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
    """Fetch price history from Deribit"""
    async with aiohttp.ClientSession() as session:
        params = {
            'instrument_name': f'{symbol}-PERPETUAL',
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
    data = await fetch_deribit_data(session, 'get_index_price', {'index_name': f'{symbol.lower()}_usd'})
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
            'greeks': data.get('greeks', {}),
            'bid_price': data.get('best_bid_price', None),
            'ask_price': data.get('best_ask_price', None)
        }
    return None

async def find_option_by_delta(session, currency, expiry_date, target_delta=0.6, option_type='call'):
    """
    Find option with strike closest to target delta using Deribit market data
    Returns: (instrument_name, strike, delta, mark_price) or None
    """
    # Get all available options for the currency
    options = await get_available_options(session, currency=currency, kind='option')
    
    if not options:
        print(f"No options available for {currency}")
        return None
    
    # Filter for calls expiring on target date
    expiry_str = expiry_date.strftime('%d%b%y').upper()  # e.g., '01JAN25'
    
    candidates = []
    for opt in options:
        name = opt['instrument_name']
        # Parse instrument name: BTC-1JAN25-50000-C
        parts = name.split('-')
        if len(parts) != 4:
            continue
        
        opt_currency, opt_expiry, strike_str, opt_type = parts
        if opt_currency != currency or opt_type.upper() != option_type[0].upper():
            continue
        if opt_expiry != expiry_str:
            continue
        
        try:
            strike = float(strike_str)
            candidates.append((name, strike))
        except ValueError:
            continue
    
    if not candidates:
        print(f"No {option_type} options found expiring on {expiry_str}")
        return None
    
    # Get market data for all candidates
    best_option = None
    min_delta_diff = 999.0
    
    for name, strike in candidates:
        opt_data = await get_option_price(session, name)
        if not opt_data or 'greeks' not in opt_data:
            continue
        
        delta = opt_data['greeks'].get('delta', None)
        if delta is None:
            continue
        
        delta_diff = abs(delta - target_delta)
        if delta_diff < min_delta_diff:
            min_delta_diff = delta_diff
            best_option = (name, strike, delta, opt_data['mark_price'])
    
    return best_option

async def get_option_value_by_strike(session, currency, expiry_date, strike, option_type='call'):
    """
    Get market data for a specific option by strike and expiry
    Returns: (instrument_name, mark_price, delta) or None
    """
    expiry_str = expiry_date.strftime('%d%b%y').upper()
    instrument_name = f"{currency}-{expiry_str}-{int(strike)}-{option_type[0].upper()}"
    
    opt_data = await get_option_price(session, instrument_name)
    if not opt_data:
        return None
    
    delta = opt_data.get('greeks', {}).get('delta', None)
    return (instrument_name, opt_data['mark_price'], delta)

async def load_symbol_history(symbol, duration_days=730):
    """Load symbol historical data"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=duration_days)
    
    start_ts = int(start_date.timestamp() * 1000)
    end_ts = int(end_date.timestamp() * 1000)
    
    print(f"Fetching {symbol} data from {start_date} to {end_date}")
    df = await get_price_history(symbol, start_ts, end_ts, resolution='1D')
    
    if df.empty:
        print("No data received from Deribit")
        return df
    
    # Calculate returns
    df['Return'] = df['Close'].pct_change()
    df['Drop'] = df['Return'] < -0.01  # Buy when return is less than 1%
    df = df.dropna()
    
    return df

async def main(symbol):
    # Load historical data
    df = await load_symbol_history(symbol, duration_days=730)  # 2 years
    
    if df.empty:
        print(f"Failed to load {symbol} data")
        return
    
    print(f"Loaded {len(df)} days of {symbol} data")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Price range: ${df['Close'].min():.2f} to ${df['Close'].max():.2f}")
    
    # Parameters
    T_initial = 2.0  # Initial time to expiration in years for LEAPS
    initial_capital = 100000.0
    position_size = 0.05 * initial_capital  # 5% per position
    max_positions = 5
    
    # Initial allocations
    start_date = df.index[0]
    symbol_price_start = df.loc[start_date, 'Close']
    symbol_amount = (0.7 * initial_capital) / symbol_price_start  # Buy and hold 70%
    cash = 0.3 * initial_capital  # 30% cash for options
    
    # List to hold option positions
    options_positions = []
    
    # List to track daily portfolio value
    portfolio_history = pd.DataFrame(index=df.index, columns=['portfolio_value'])
    
    # Create session for API calls
    async with aiohttp.ClientSession() as session:
        for date in df.index:
            S = df.loc[date, 'Close']
            
            # 1. Update options and check for profit-taking sells or expirations
            to_sell_indices = []
            for i, pos in enumerate(options_positions):
                delta_days = (pos['exp_date'] - date).days
                
                if delta_days <= 0:
                    # Expire: add intrinsic value
                    intrinsic_value = max(S - pos['K'], 0) * pos['contracts']
                    cash += intrinsic_value
                    to_sell_indices.append(i)
                    print(f"{date.date()} EXPIRE: {pos['contracts']:.4f} contracts, S=${S:.2f}, K=${pos['K']:.2f}, cost=${pos['buy_cost']:.2f}, value=${intrinsic_value:.2f}")
                    continue
                
                # Get current market value from Deribit
                opt_data = await get_option_value_by_strike(session, symbol, pos['exp_date'], pos['K'], 'call')
                
                if opt_data:
                    _, current_premium, _ = opt_data
                    current_value = current_premium * pos['contracts']
                    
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
                        opt_data = await get_option_value_by_strike(session, symbol, pos['exp_date'], pos['K'], 'call')
                        if opt_data:
                            _, current_premium, _ = opt_data
                            current_value = current_premium * pos['contracts']
                        else:
                            # Fallback to intrinsic value if market data unavailable
                            current_value = max(S - pos['K'], 0) * pos['contracts']
                        cash += current_value
                        print(f"{date.date()} FORCE SELL: {pos['contracts']:.4f} contracts, S=${S:.2f}, K=${pos['K']:.2f}, cost=${pos['buy_cost']:.2f}, value=${current_value:.2f}")
                    buy_triggered = True
                elif len(options_positions) < max_positions and cash >= position_size:
                    buy_triggered = True
                
                if buy_triggered and cash >= position_size:
                    # Buy new LEAPS Call using Deribit market data
                    exp_date = date + timedelta(days=int(365 * T_initial))
                    
                    option_info = await find_option_by_delta(session, symbol, exp_date, target_delta=0.6, option_type='call')
                    
                    if option_info:
                        instrument_name, K, delta, buy_premium = option_info
                        contracts = position_size / buy_premium
                        actual_cost = contracts * buy_premium
                        cash -= actual_cost
                        
                        options_positions.append({
                            'buy_date': date,
                            'K': K,
                            'buy_premium': buy_premium,
                            'contracts': contracts,
                            'exp_date': exp_date,
                            'buy_cost': actual_cost,
                            'instrument_name': instrument_name
                        })
                        print(f"{date.date()} BUY: {contracts:.4f} contracts, {instrument_name}, S=${S:.2f}, K=${K:.2f}, premium=${buy_premium:.2f}, cost=${actual_cost:.2f}, delta={delta:.3f}")
                    else:
                        print(f"{date.date()} BUY FAILED: No suitable option found for target delta 0.6")
            
            # 3. Compute total portfolio value
            symbol_value = symbol_amount * S
            options_value = 0.0
            for pos in options_positions:
                opt_data = await get_option_value_by_strike(session, symbol, pos['exp_date'], pos['K'], 'call')
                if opt_data:
                    _, current_premium, _ = opt_data
                    options_value += current_premium * pos['contracts']
                else:
                    # Fallback to intrinsic value
                    options_value += max(S - pos['K'], 0) * pos['contracts']
            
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
    # symbol = "ETH"

    portfolio_history = asyncio.run(main(symbol))
    
    # Optional: Plot results
    try:
        import matplotlib.pyplot as plt
        portfolio_history['portfolio_value'].plot(figsize=(12, 6), title=f'{symbol} Options Strategy Portfolio Value')
        plt.ylabel('Portfolio Value ($)')
        plt.xlabel('Date')
        plt.grid(True)
        plt.savefig(f'../{symbol.lower()}_options_backtest_chart.png')
        print(f"Chart saved to '../{symbol.lower()}_options_backtest_chart.png'")
    except ImportError:
        print("Install matplotlib to generate charts: pip install matplotlib")