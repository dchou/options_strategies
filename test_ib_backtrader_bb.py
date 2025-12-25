# https://www.youtube.com/watch?v=c2Pf2fgpqG4,
import backtrader as bt
import yfinance as yf
from ib_async import IB, Stock, util
from datetime import datetime
import math
from scipy.stats import norm
import pandas as pd
import numpy as np
from src.utils import (
    Volatility, get_strike, find_strike_by_delta, fetch_ib_data,
    bs_call_price, bs_call_price_delta, bs_call_price_greeks,
    bs_put_price, bs_put_price_delta, bs_put_price_greeks
)

IBGW_HOST = '127.0.0.1'
IBGW_PORT = 4002
IBGW_CLIENT_ID = 19


# Bollinger Bands Options Strategy based on video content
# - Entry: When price at upper band, sell call credit spread
# - When at lower band, sell put credit spread
# - Otherwise, sell iron condor
# - Use delta to select strikes (approx 1 std dev out)
# - Exit: Profit target (e.g., 50% of credit captured), stop loss (e.g., loss 100% of credit), or low remaining time
# - Simulate option spreads using Black-Scholes with historical volatility
class BollingerOptionsStrategy(bt.Strategy):
    params = (
        ('initial_cash', 100_000),  # Starting capital
        ('maturity_days', 45),      # Option maturity in days
        ('risk_free_rate', 0.04),   # Assumed risk-free rate
        ('profit_target', 0.50),    # Capture 50% of max profit (credit)
        ('stop_loss_multiplier', 2.0),  # Stop if current spread >= 2 * entry credit (loss = credit)
        ('min_remaining_days', 7),  # Roll or exit if less
        ('bb_period', 20),          # Bollinger Bands period
        ('bb_devfactor', 2.0),      # Bollinger Bands deviation factor
        ('delta_sold', 0.16),       # Delta for sold option
        ('delta_bought', 0.05),     # Delta for bought option
    )

    def log(self, txt):
        dt = self.datas[0].datetime.date(0)
        print(f'{dt.isoformat()} {txt}')

    def __init__(self):
        self.bb = bt.indicators.BollingerBands(period=self.p.bb_period, devfactor=self.p.bb_devfactor)
        self.vol = Volatility()
        self.in_position = False
        self.entry_credit = 0
        self.num = 0
        self.position_type = None
        self.K_short_call = 0
        self.K_long_call = 0
        self.K_short_put = 0
        self.K_long_put = 0
        self.entry_bar = 0
        self.cash = self.p.initial_cash
        self.total_value = self.p.initial_cash
        self.maturity_years = self.p.maturity_days / 365.0
        self.min_remaining_years = self.p.min_remaining_days / 365.0

    def next(self):
        current_bar = len(self)
        S = self.data.close[0]
        vol = self.vol[0]
        if vol <= 0:
            return  # Skip if no volatility

        if not self.in_position:
            T = self.maturity_years
            r = self.p.risk_free_rate
            delta_sold_call = self.p.delta_sold
            delta_bought_call = self.p.delta_bought
            delta_sold_put = -self.p.delta_sold
            delta_bought_put = -self.p.delta_bought

            if S >= self.bb.top[0]:
                # Sell call credit spread
                K_short = get_strike(S, T, r, vol, delta_sold_call, 'call')
                K_long = get_strike(S, T, r, vol, delta_bought_call, 'call')
                if K_long <= K_short:
                    return  # Invalid strikes
                call_short_p = bs_call_price(S, K_short, T, r, vol)
                call_long_p = bs_call_price(S, K_long, T, r, vol)
                credit = call_short_p - call_long_p
                if credit <= 0:
                    return
                width = K_long - K_short
                max_loss_per = width - credit
                if max_loss_per <= 0:
                    return
                self.num = self.cash / max_loss_per
                self.cash += self.num * credit
                self.K_short_call = K_short
                self.K_long_call = K_long
                self.entry_credit = credit
                self.position_type = 'call_credit'
                self.in_position = True
                self.entry_bar = current_bar
                self.log(f'Entry Call Credit: S={S:.2f}, Credit={credit:.2f}, Width={width:.2f}')
            elif S <= self.bb.bot[0]:
                # Sell put credit spread
                K_short = get_strike(S, T, r, vol, delta_sold_put, 'put')
                K_long = get_strike(S, T, r, vol, delta_bought_put, 'put')
                if K_short <= K_long:
                    return  # Invalid
                put_short_p = bs_put_price(S, K_short, T, r, vol)
                put_long_p = bs_put_price(S, K_long, T, r, vol)
                credit = put_short_p - put_long_p
                if credit <= 0:
                    return
                width = K_short - K_long
                max_loss_per = width - credit
                if max_loss_per <= 0:
                    return
                self.num = self.cash / max_loss_per
                self.cash += self.num * credit
                self.K_short_put = K_short
                self.K_long_put = K_long
                self.entry_credit = credit
                self.position_type = 'put_credit'
                self.in_position = True
                self.entry_bar = current_bar
                self.log(f'Entry Put Credit: S={S:.2f}, Credit={credit:.2f}, Width={width:.2f}')
            # else:
            #     # Sell iron condor
            #     # Call side
            #     K_short_call = get_strike(S, T, r, vol, delta_sold_call, 'call')
            #     K_long_call = get_strike(S, T, r, vol, delta_bought_call, 'call')
            #     if K_long_call <= K_short_call:
            #         return
            #     call_short_p = bs_call_price(S, K_short_call, T, r, vol)
            #     call_long_p = bs_call_price(S, K_long_call, T, r, vol)
            #     call_credit = call_short_p - call_long_p
            #     call_width = K_long_call - K_short_call
            #     # Put side
            #     K_short_put = get_strike(S, T, r, vol, delta_sold_put, 'put')
            #     K_long_put = get_strike(S, T, r, vol, delta_bought_put, 'put')
            #     if K_short_put <= K_long_put:
            #         return
            #     put_short_p = bs_put_price(S, K_short_put, T, r, vol)
            #     put_long_p = bs_put_price(S, K_long_put, T, r, vol)
            #     put_credit = put_short_p - put_long_p
            #     put_width = K_short_put - K_long_put
            #     credit = call_credit + put_credit
            #     if credit <= 0:
            #         return
            #     max_loss_per = max(call_width, put_width) - credit
            #     if max_loss_per <= 0:
            #         return
            #     self.num = self.cash / max_loss_per
            #     self.cash += self.num * credit
            #     self.K_short_call = K_short_call
            #     self.K_long_call = K_long_call
            #     self.K_short_put = K_short_put
            #     self.K_long_put = K_long_put
            #     self.entry_credit = credit
            #     self.position_type = 'iron_condor'
            #     self.in_position = True
            #     self.entry_bar = current_bar
            #     self.log(f'Entry Iron Condor: S={S:.2f}, Credit={credit:.2f}')
        else:
            days_passed = current_bar - self.entry_bar
            remaining_T = self.maturity_years - (days_passed / 252.0)
            if remaining_T < 0:
                remaining_T = 0
            r = self.p.risk_free_rate
            current_spread = 0.0
            if self.position_type == 'call_credit':
                call_short_curr = bs_call_price(S, self.K_short_call, remaining_T, r, vol)
                call_long_curr = bs_call_price(S, self.K_long_call, remaining_T, r, vol)
                current_spread = call_short_curr - call_long_curr
            elif self.position_type == 'put_credit':
                put_short_curr = bs_put_price(S, self.K_short_put, remaining_T, r, vol)
                put_long_curr = bs_put_price(S, self.K_long_put, remaining_T, r, vol)
                current_spread = put_short_curr - put_long_curr
            # elif self.position_type == 'iron_condor':
            #     call_short_curr = bs_call_price(S, self.K_short_call, remaining_T, r, vol)
            #     call_long_curr = bs_call_price(S, self.K_long_call, remaining_T, r, vol)
            #     put_short_curr = bs_put_price(S, self.K_short_put, remaining_T, r, vol)
            #     put_long_curr = bs_put_price(S, self.K_long_put, remaining_T, r, vol)
            #     current_spread = (call_short_curr - call_long_curr) + (put_short_curr - put_long_curr)
            profit_pct = (self.entry_credit - current_spread) / self.entry_credit

            # Exit conditions
            if profit_pct >= self.p.profit_target or current_spread >= self.p.stop_loss_multiplier * self.entry_credit or remaining_T < self.min_remaining_years:
                self.cash -= self.num * current_spread
                self.in_position = False
                self.total_value = self.cash + self.num * (-current_spread) if self.in_position else self.cash
                
                if profit_pct >= self.p.profit_target:
                    self.log(f'TP: S={S:.2f}, Profit %={profit_pct*100:.2f}, Remaining T={remaining_T:.2f} total_value={self.total_value:.2f}')
                elif current_spread >= self.p.stop_loss_multiplier * self.entry_credit:
                    self.log(f'SL: S={S:.2f}, Profit %={profit_pct*100:.2f}, Remaining T={remaining_T:.2f} total_value={self.total_value:.2f}')
                else:
                    self.log(f'Expire: S={S:.2f}, Profit %={profit_pct*100:.2f}, Remaining T={remaining_T:.2f} total_value={self.total_value:.2f}')
            else:
                self.total_value = self.cash + self.num * (-current_spread) if self.in_position else self.cash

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
    cerebro.addstrategy(BollingerOptionsStrategy)
    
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