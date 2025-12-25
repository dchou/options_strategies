import backtrader as bt
import yfinance as yf
from ib_async import IB, Stock, util
from datetime import datetime
import math
from scipy.stats import norm
import pandas as pd
import numpy as np
from src.utils import (
    Volatility, get_strike, find_strike_by_delta, fetch_ib_data, fetch_ib_data,
    bs_call_price, bs_call_price_delta, bs_call_price_greeks,
    bs_put_price, bs_put_price_delta, bs_put_price_greeks
)

IBGW_HOST = '127.0.0.1'
IBGW_PORT = 4002
IBGW_CLIENT_ID = 19

# LEAPS Strategy based on inferred video conditions
# Note: Since the exact entry/exit rules from the video are not available in the provided document or searches,
# I've inferred typical LEAPS long call rules:
# - Stock selection: Any stock, but test on growth stocks like tech (user can specify).
# - Entry: When stock price crosses above 50-day SMA (simple bullish signal), and volatility is reasonable (<0.4).
# - Buy ATM LEAPS call with 2 years maturity.
# - Exit: Profit target 50% (inspired by 62% in 3 weeks example), stop loss 20%, or if remaining time < 0.5 years.
# - Risks considered: Time decay, volatility changes (using historical vol), leverage.
# For real accuracy, adjust based on actual video transcript if available.
# This simulates option prices using Black-Scholes with historical volatility.
class LeapsStrategy(bt.Strategy):
    params = (
        ('initial_cash', 100_000),  # Starting capital
        ('strike_ratio', 1.0),    # 1.0 for ATM, <1 for ITM
        ('maturity_years', 2.0),  # LEAPS maturity
        ('risk_free_rate', 0.04), # Assumed risk-free rate
        ('vol_threshold', 0.4),   # Max vol for entry
        ('profit_target', 0.50),  # 50% profit
        ('stop_loss', 0.20),      # 20% loss
        ('min_remaining_years', 0.5),  # Roll or exit if less
        ('ma_period', 50),        # SMA for entry
    )

    def log(self, txt):
        dt = self.datas[0].datetime.date(0)
        print(f'{dt.isoformat()} {txt}')

    def __init__(self):
        self.sma = bt.indicators.SimpleMovingAverage(period=self.p.ma_period)
        self.vol = Volatility()
        self.in_position = False
        self.entry_option_price = 0
        self.current_option_value = 0
        self.entry_bar = 0
        self.K = 0
        self.cash = self.p.initial_cash
        self.total_value = self.p.initial_cash

    def next(self):
        current_bar = len(self)
        S = self.data.close[0]
        vol = self.vol[0]

        if not self.in_position:
            # Entry conditions: Price > SMA, vol < threshold
            if S > self.sma[0] and vol < self.p.vol_threshold:
                self.K = S * self.p.strike_ratio
                self.entry_bar = current_bar
                remaining_T = self.p.maturity_years
                self.entry_option_price = bs_call_price(S, self.K, remaining_T, self.p.risk_free_rate, vol)
                if self.entry_option_price == 0:
                    return  # Invalid
                # Simulate buying with all cash (assuming 1 unit for simplicity, scale by cash)
                self.current_option_value = self.cash
                self.cash = 0
                self.in_position = True
                self.log(f'Entry:  S={S:.2f}, K={self.K:.2f}, Vol={vol:.2f}, Option Price={self.entry_option_price:.2f}')
        else:
            days_passed = (current_bar - self.entry_bar)
            remaining_T = self.p.maturity_years - (days_passed / 252.0)
            current_option_price = bs_call_price(S, self.K, remaining_T, self.p.risk_free_rate, vol)
            # Current value scaled
            current_value = (current_option_price / self.entry_option_price) * self.current_option_value
            profit_pct = (current_option_price - self.entry_option_price) / self.entry_option_price

            # Exit conditions
            if profit_pct >= self.p.profit_target or profit_pct <= -self.p.stop_loss or remaining_T < self.p.min_remaining_years:
                self.cash = current_value
                self.in_position = False
                self.total_value = self.cash + (current_value if self.in_position else 0)
                
                if profit_pct >= self.p.profit_target:
                    self.log(f'TP:     S={S:.2f}, Profit %={profit_pct*100:.2f}, Remaining T={remaining_T:.2f} total_value={self.total_value:.2f}')
                elif profit_pct <= -self.p.stop_loss:
                    self.log(f'SL:     S={S:.2f}, Profit %={profit_pct*100:.2f}, Remaining T={remaining_T:.2f} total_value={self.total_value:.2f}')
                elif remaining_T < self.p.min_remaining_years:
                    self.log(f'Expire: S={S:.2f}, Profit %={profit_pct*100:.2f}, Remaining T={remaining_T:.2f} total_value={self.total_value:.2f}')
            
            else:
                self.total_value = self.cash + (current_value if self.in_position else 0)

    def stop(self):
        self.log(f'Final Portfolio Value: {self.total_value:.2f}')

# Function to run backtest for a stock
def run_backtest(stock, fromdate=datetime(2020, 1, 1), todate=datetime(2025, 12, 23), use_ib=True):
    if use_ib:
        # Note: Requires IB TWS/Gateway running, and ib_async library installed.
        ib = IB()
        ib.connect(IBGW_HOST, IBGW_PORT, clientId=IBGW_CLIENT_ID)

        df = fetch_ib_data(ib, stock, fromdate, todate)
        if df.empty:
            print(f"No data for {stock}")
            return
        else:
            print(f"Fetched IBKR data: {len(df)} rows")
        data = bt.feeds.PandasData(dataname=df)
    else:
        ## Download data using yfinance
        df = yf.download(stock, start=fromdate, end=todate)
        data = bt.feeds.PandasData(dataname=df)
    
    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.addstrategy(LeapsStrategy)

    # Add popular analyzers
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='tradeanalyzer')
    
    thestrats = cerebro.run()
    strat = thestrats[0]
    
    # Print analyzer results
    print('Sharpe Ratio:', strat.analyzers.sharpe.get_analysis()['sharperatio'])
    print('Max Drawdown (%):', strat.analyzers.drawdown.get_analysis()['max']['drawdown'])
    # trades_analysis = strat.analyzers.tradeanalyzer.get_analysis()
    # print('Total Trades:', trades_analysis['total']['total'])
    # print('Won Trades:', trades_analysis['won']['total'])
    # print('Lost Trades:', trades_analysis['lost']['total'])

    # For historical data, use data.resample or backfill as needed.
    if use_ib:
        ib.disconnect()
    
    # Plot if desired
    cerebro.plot()
    print('')

# Example usage: Test different stocks
if __name__ == '__main__':
    stocks = ['AAPL', 'TSLA', 'NVDA']  # Test different stocks
    for stock in stocks:
        print(f"\nBacktesting {stock}")
        run_backtest(stock)