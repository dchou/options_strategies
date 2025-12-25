import numpy as np
import pandas as pd
import math
import backtrader as bt
from scipy.stats import norm
from ib_async import IB, Stock, util
from datetime import timedelta, datetime

# Black-Scholes formula for call option price
def bs_call_price(S, K, T, r, sigma):
    if T <= 0:
        return max(S - K, 0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    call_price = S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return call_price

# Black-Scholes formula for put option price
def bs_put_price(S, K, T, r, sigma):
    if T <= 0:
        return max(K - S, 0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    put_price = K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return put_price

# Black-Scholes Call option pricing model
def bs_call_price_delta(S, K, T, r, sigma):
    if T <= 0:
        return max(S - K, 0), 1 if S > K else 0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    return call_price, delta


#### Black-Scholes pricing (CALL only, LEAPS)
def bs_call_price_greeks(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return max(S - K, 0), 1 if S > K else 0

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    theta = -(S * sigma * norm.pdf(d1)) / (2 * np.sqrt(T))
    vega = S * np.sqrt(T) * norm.pdf(d1)

    return price, delta, gamma, theta, vega

import numpy as np
from scipy.stats import norm

# Black-Scholes Put option pricing and delta only
def bs_put_price_delta(S, K, T, r, sigma):
    """
    Returns Put price and Delta for a European Put option using Black-Scholes.
    
    Parameters:
        S     : current stock price
        K     : strike price
        T     : time to maturity (in years)
        r     : risk-free interest rate (annual)
        sigma : volatility (annual)
    
    Returns:
        put_price : Put option price
        delta     : Delta of the Put
    """
    if T <= 0:
        return max(K - S, 0), -1 if S < K else 0
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    delta = -norm.cdf(-d1)  # equivalent to norm.cdf(d1) - 1
    
    return put_price, delta


# Black-Scholes Put option pricing with full Greeks
def bs_put_price_greeks(S, K, T, r, sigma):
    """
    Returns Put price and Greeks (Delta, Gamma, Theta, Vega) for a European Put option.
    
    Parameters:
        S     : current stock price
        K     : strike price
        T     : time to maturity (in years)
        r     : risk-free interest rate (annual)
        sigma : volatility (annual)
    
    Returns:
        price : Put option price
        delta : Delta
        gamma : Gamma
        theta : Theta (daily decay approximated as annual/365, but returned as annual rate)
        vega  : Vega
    """
    if T <= 0 or sigma <= 0:
        intrinsic = max(K - S, 0)
        delta = -1 if S < K else 0
        return intrinsic, delta, 0.0, 0.0, 0.0

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    delta = -norm.cdf(-d1)          # Put delta = Call delta - 1
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))  # Same as call
    theta = -(S * sigma * norm.pdf(d1)) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)
    vega = S * np.sqrt(T) * norm.pdf(d1)  # Same as call

    return price, delta, gamma, theta, vega

# Function to calculate strike for given delta
def get_strike(S, T, r, sigma, delta, option_type='call'):
    if sigma <= 0:
        return S  # Fallback
    if option_type == 'call':
        if delta <= 0 or delta >= 1:
            return S
        d1 = norm.ppf(delta)
    elif option_type == 'put':
        if delta >= 0 or delta <= -1:
            return S
        d1 = norm.ppf(delta + 1)
    else:
        raise ValueError("Invalid option_type")
    exp_term = math.exp(-d1 * sigma * math.sqrt(T) + (r + 0.5 * sigma**2) * T)
    K = S * exp_term
    return K

# Find strike by target delta
def find_strike_by_delta(S, T, r, sigma, target_delta=0.6):
    candidates = np.arange(S * 0.5, S * 1.5, 0.5)
    best_K = candidates[0]
    min_diff = 1.0
    for K in candidates:
        _, delta = bs_call_price_delta(S, K, T, r, sigma)
        diff = abs(delta - target_delta)
        if diff < min_diff:
            min_diff = diff
            best_K = K
    return best_K

# Function to fetch historical data from IBKR using ib_insync
def fetch_ib_data(ib, symbol, fromdate, todate, exchange='SMART', currency='USD'):
    contract = Stock(symbol, exchange, currency)
    ib.qualifyContracts(contract)
    
    # Request historical data
    bars = ib.reqHistoricalData(
        contract,
        endDateTime=todate,
        durationStr='5 Y',  # Adjust duration as needed, e.g., '1 Y', '2 Y'
        barSizeSetting='1 day',
        whatToShow='TRADES',
        useRTH=True,
        formatDate=1
    )
    
    if not bars:
        raise ValueError(f"No data returned for {symbol}")
    
    df = util.df(bars)
    df = df[['date', 'open', 'high', 'low', 'close', 'volume']]
    df.set_index('date', inplace=True)
    df.index = pd.to_datetime(df.index)
    df = df[(df.index >= fromdate) & (df.index <= todate)]
    
    return df

# Custom volatility indicator (annualized volatility based on daily returns)
class Volatility(bt.Indicator):
    lines = ('vol',)
    params = (('period', 252),)

    def __init__(self):
        self.addminperiod(self.p.period + 1)

    def next(self):
        prices = self.data.get(size=self.p.period)
        if len(prices) < self.p.period:
            return
        returns = np.log(np.array(prices[1:]) / np.array(prices[:-1]))
        std = np.std(returns)
        self.lines.vol[0] = std * math.sqrt(252)  # Annualize
