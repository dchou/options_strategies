#### Correct execution order (end-to-end)
# Step A. IBKR → MongoDB  (slow, async, network-bound)
# Step B. MongoDB → Redis (fast, local, memory)
# Step C. Redis → Backtrader (ultra-fast, synchronous)

#### MongoDB Collections (Created Automatically)
#   * stock_bars
#   * option_chains
#   * option_quotes

#### MongoDB Indexes (run once):

# from pymongo import MongoClient, ASCENDING
# 
# db = MongoClient().trading
# db.stock_bars.create_index([("symbol",1),("date",1)], unique=True)
# db.option_chains.create_index(
#     [("symbol",1),("expiry",1),("strike",1),("right",1)],
#     unique=True
# )
# db.option_quotes.create_index(
#     [("conId",1),("date",1)],
#     unique=True
# )

#### IBKR → MongoDB Ingestion
import asyncio, os
from ib_async import IB, Stock, Option, util
from pymongo import MongoClient, UpdateOne
from datetime import datetime, date
from tqdm import tqdm
import numpy as np
import pandas as pd
import math
from scipy.stats import norm

IB_HOST = "127.0.0.1"
IB_PORT = 4002     # IBGW: 4002 paper, 4001: live. TWS: 7497 paper, 7496 live
IB_CLIENT_ID = 11
DEFAULT_SYMBOL = "QQQ"     # Default

# -------------------------------
# Error handler for IB events
# -------------------------------
def error_handler(reqId, errorCode, errorString, contract):
    # Error 200, reqId 212: No security definition has been found for the request, contract: Option(symbol='QQQ', lastTradeDateOrContractMonth='20260102', strike=529.0, right='C', exchange='SMART')
    # Error 354, reqId 103: Requested market data is not subscribed. Check API status by selecting the Account menu then under Management choose Market Data Subscription Manager and/or availability of delayed data.QQQ JAN 02 '26 425 Call (QQQ   260102C00425000) /TOP/ALL
    ####
    # Error 2104, reqId -1: Market data farm connection is OK:usfarm
    # Error 2106, reqId -1: HMDS data farm connection is OK:ushmds
    # Error 2158, reqId -1: Sec-def data farm connection is OK:secdefil
    # Error 2107, reqId -1: HMDS data farm connection is inactive but should be available upon demand.ushmds
    # Error 10091, reqId 215: Part of requested market data requires additional subscription for API. See link in 'Market Data Connections' dialog for more details.Delayed market data is available.QQQ NASDAQ.NMS/TOP/ALL, contract: Option(conId=831196408, symbol='QQQ', lastTradeDateOrContractMonth='20260102', strike=530.0, right='C', multiplier='100', exchange='SMART', currency='USD', localSymbol='QQQ   260102C00530000', tradingClass='QQQ')
    if errorCode == 200:
        print(f"Error 200, reqId {reqId}: No security definition — {contract}")
    else:
        print(f"Error {errorCode}, reqId {reqId}: {errorString}")

#### Download & Store Daily Stock Bars
async def ingest_stock_bars(
    ib, 
    db, 
    symbol: str =DEFAULT_SYMBOL,
    duration: str = "30 Y",
    bar_size: str = "1 day"
):
    parquet_filename = f'../{symbol}_{duration}_{bar_size}.parquet'.replace(' ','')
    
    # re-use IB bars 
    if os.path.exists(parquet_filename):
        print(f"Re-use IB bars from file - {parquet_filename}")
        df = pd.read_parquet(parquet_filename)
    else:   
        contract = Stock(
            symbol=symbol, 
            exchange="SMART", 
            currency="USD", 
            primaryExchange="NASDAQ")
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
        print(f"Write IB bars to file for re-use - {parquet_filename}")
        df.to_parquet(parquet_filename)

    for idx, bar in df.iterrows():
        doc = {
            "symbol": symbol,
            #DC "date": b.date.date(),
            #DC "date": datetime.combine(b.date, datetime.min.time()),
            #DC "date": datetime.combine(bar.date, datetime.min.time()) if isinstance(bar.date, date) else bar.date,
            "date": bar.date,
            "open": bar.open,
            "high": bar.high,
            "low": bar.low,
            "close": bar.close,
            "volume": bar.volume,
        }

        # doc["date"]: datetime.datetime(1999, 3, 10, 0, 0)
        db.stock_bars.update_one(
            {"symbol": symbol, "date": doc["date"]},
            {"$set": doc},
            upsert=True,
        )

#### Download Option Chains (LEAPS Calls Only)
async def ingest_option_chains(ib, db, symbol=DEFAULT_SYMBOL):
    stk = Stock(symbol, "SMART", "USD")
    await ib.qualifyContractsAsync(stk)

    chains = await ib.reqSecDefOptParamsAsync(
        stk.symbol, "", stk.secType, stk.conId
    )

    # Filter to SMART only.
    # This will save a lot of time.
    # You do not need to loop through all exchanges.
    # You typically want to pick one “primary” exchange for trading / backtesting. For US equities:
    #   * SMART: IB’s smart routing; usually preferred
    #   * Or the primary exchange of the stock (for QQQ: NASDAQ)
    # All other exchanges are mostly duplicates, except some spreads or exotic listings.
    # Most of them have exactly the same strikes and expirations, but different exchanges.
    chains = [c for c in chains if c.exchange == "SMART"]

    now_year = datetime.now().year

    for c in chains:
        if c.tradingClass != symbol:
            continue

        for exp in c.expirations:
            if int(exp[:4]) < now_year + 1:
                continue  # LEAPS only

            for strike in c.strikes:
                db.option_chains.update_one(
                    {
                        "symbol": symbol,
                        "expiry": exp,
                        "strike": strike,
                        "right": "C",
                    },
                    {
                        "$set": {
                            "symbol": symbol,
                            "expiry": exp,
                            "strike": strike,
                            "right": "C",
                        }
                    },
                    upsert=True,
                )

#### Helper: get underlying price + volatility from MongoDB
def get_underlying_price_and_hv(db, symbol, window=60):
    bars = list(
        db.stock_bars
        .find({"symbol": symbol})
        .sort("date", 1)
    )
    if len(bars) < window:
        return None, None

    df = pd.DataFrame(bars)
    df["logret"] = np.log(df["close"] / df["close"].shift(1))
    hv = df["logret"].rolling(window).std().iloc[-1] * np.sqrt(252)

    return df.iloc[-1]["close"], hv

#### Download Option Prices + IV + Greeks
# This is the most important part. (optimized for speed version)
async def ingest_option_quotes(ib, db, symbol="QQQ", max_contracts=200, r=0.03, force_use_bs_call=True):
    """
    Ingest option quotes for historical backtesting.
    If IBKR market data is unavailable, fallback to Black-Scholes pricing.
    Quotes are stored in MongoDB with historical dates aligned to stock bars.
    """
    
    # Load historical stock bars
    bars = list(db.stock_bars.find({"symbol": symbol}).sort("date", 1))
    if len(bars) < 60:
        print(f"Not enough stock bars for volatility calculation. len(bars)= {len(bars)}")
        return

    # Precompute HV (60-day rolling)
    df_bars = pd.DataFrame(bars)
    df_bars["logret"] = np.log(df_bars["close"] / df_bars["close"].shift(1))
    df_bars["hv"] = df_bars["logret"].rolling(60).std() * math.sqrt(252)
    df_bars = df_bars.dropna(subset=["hv"])
    valid_bars = df_bars.to_dict("records")

    # Load option chains
    chains = list(db.option_chains.find({"symbol": symbol}).limit(max_contracts))
    chains = [c for c in chains if c["right"] == "C"]  # LEAPS calls only

    
    # Qualify all contracts asynchronously
    qual_tasks = []
    for c in chains:
        opt = Option(
            symbol=symbol,
            lastTradeDateOrContractMonth=c["expiry"],
            strike=c["strike"],
            right="C",
            exchange="SMART",
            currency="USD",
        )
        qual_tasks.append(ib.qualifyContractsAsync(opt))
        c["_opt_obj"] = opt  # store reference for later

    if not force_use_bs_call:
        # Run all qualify contracts concurrently
        await asyncio.gather(*qual_tasks)

        # Build a dict for quick IBKR tickers lookup
        ib_ticker_cache = {}

        async def fetch_ticker(opt):
            try:
                tickers = await ib.reqTickersAsync(opt)
                if tickers:
                    ib_ticker_cache[opt.conId] = tickers[0]
            except Exception:
                pass

        # Fetch all IBKR tickers concurrently
        fetch_tasks = [
            fetch_ticker(c["_opt_obj"]) for c in chains if getattr(c["_opt_obj"], "conId", None)
        ]
        if fetch_tasks:
            await asyncio.gather(*fetch_tasks)

    # Prepare bulk MongoDB operations
    bulk_ops = []

    for bar in tqdm(valid_bars, desc="Option quotes"):
        quote_date = bar["date"]
        S = bar["close"]
        sigma = bar["hv"]

        for c in chains:
            opt = c["_opt_obj"]
            if not force_use_bs_call:
                if not getattr(opt, "conId", None):
                    continue  # skip unqualified

            expiry = c["expiry"]
            strike = c["strike"]
            T = (datetime.strptime(expiry, "%Y%m%d") - quote_date).days / 365
            if T <= 0:
                continue

            # Try IBKR data first
            if not force_use_bs_call:
                ticker = ib_ticker_cache.get(opt.conId)
                use_bs = False

                if ticker is None or ticker.last is None or (isinstance(ticker.last, float) and math.isnan(ticker.last)) or ticker.last <= 0:
                    use_bs = True
            else:
                use_bs = True

            if use_bs:
                price, delta, gamma, theta, vega = bs_call_price_delta(S, strike, T, r, sigma)
                iv = sigma
                source = "BS"
            else:
                price = ticker.last
                delta = getattr(ticker.modelGreeks, "delta", None)
                gamma = getattr(ticker.modelGreeks, "gamma", None)
                theta = getattr(ticker.modelGreeks, "theta", None)
                vega = getattr(ticker.modelGreeks, "vega", None)
                iv = getattr(ticker.modelGreeks, "impliedVol", sigma)
                source = "IBKR"

            doc = {
                "symbol": symbol,
                "conId": opt.conId,
                "date": quote_date,
                "expiry": expiry,
                "strike": strike,
                "right": "C",
                "last": float(price),
                "iv": float(iv) if iv else None,
                "delta": delta,
                "gamma": gamma,
                "theta": theta,
                "vega": vega,
                "source": source,
            }

            bulk_ops.append(
                UpdateOne(
                    {
                        "symbol": symbol,
                        "date": quote_date,
                        "expiry": expiry,
                        "strike": strike,
                        "right": "C",
                    },
                    {"$set": doc},
                    upsert=True,
                )
            )
    print(f"Bulk write all docs at once... {len(bulk_ops)} docs")
    # Bulk write all docs at once
    if bulk_ops:
        db.option_quotes.bulk_write(bulk_ops)

## not optimized version, took long time to run
# async def ingest_option_quotes(ib, db, symbol=DEFAULT_SYMBOL, max_contracts=200):
#     """
#     Ingest option quotes.
#     If IBKR option market data is unavailable, fallback to Black-Scholes pricing.
#     Quotes are stored with HISTORICAL dates aligned to stock bars.
#     """
#     _use_bs_calc = True # Force to use bs_calc, not use IBKR
# 
#     r = 0.03  # risk-free rate
# 
#     # Load all stock bars (historical timeline)
#     bars = list(
#         db.stock_bars
#         .find({"symbol": symbol})
#         .sort("date", 1)
#     )
# 
#     if len(bars) < 60:
#         print("Not enough stock bars for volatility calculation")
#         return
# 
#     # Load option chains
#     chains = list(
#         db.option_chains
#         .find({"symbol": symbol})
#         .limit(max_contracts)
#     )
# 
#     # for bar_idx in range(60, len(bars)): 
#     for bar_idx in tqdm(range(60, len(bars)), desc="Option bars"):
#         bar = bars[bar_idx]
# 
#         quote_date = bar["date"]            # ✅ HISTORICAL DATE
#         S = bar["close"]
# 
#         # Compute HV up to THIS DATE
#         hist = bars[: bar_idx + 1]
#         df = pd.DataFrame(hist)
#         df["logret"] = np.log(df["close"] / df["close"].shift(1))
#         sigma = df["logret"].rolling(60).std().iloc[-1] * np.sqrt(252)
# 
#         if sigma is None or np.isnan(sigma) or sigma <= 0:
#             continue
# 
#         for c in chains:
#             if c["right"] != "C":
#                 continue  # LEAPS calls only
# 
#             expiry = c["expiry"]
#             strike = c["strike"]
# 
#             T = (datetime.strptime(expiry, "%Y%m%d") - quote_date).days / 365
#             if T <= 0:
#                 continue
# 
#             opt = Option(
#                 symbol=symbol,
#                 lastTradeDateOrContractMonth=expiry,
#                 strike=strike,
#                 right="C",
#                 exchange="SMART",
#                 currency="USD",
#             )
# 
#             # ---- Qualify contract ----
#             if not _use_bs_calc:
#                 try:
#                     await ib.qualifyContractsAsync(opt)
#                 except Exception:
#                     continue
# 
#                 if not getattr(opt, "conId", None):
#                     continue
# 
#                 # ---- Try IBKR quote ----
#                 use_bs = False
#                 ticker = None
# 
#                 try:
#                     tickers = await ib.reqTickersAsync(opt)
#                     ticker = tickers[0]
# 
#                     if (
#                         ticker.last is None
#                         or (isinstance(ticker.last, float) and math.isnan(ticker.last))
#                         or ticker.last <= 0
#                     ):
#                         use_bs = True
# 
#                 except Exception:
#                     use_bs = True
#             else:
#                 use_bs = True
# 
#             # ---- Fallback to Black-Scholes ----
#             if use_bs:
#                 price, delta, gamma, theta, vega = bs_call_price_delta(
#                     S, strike, T, r, sigma
#                 )
#                 iv = sigma
#                 source = "BS"
#             else:
#                 price = ticker.last
#                 delta = ticker.modelGreeks.delta if ticker.modelGreeks else None
#                 gamma = ticker.modelGreeks.gamma if ticker.modelGreeks else None
#                 theta = ticker.modelGreeks.theta if ticker.modelGreeks else None
#                 vega = ticker.modelGreeks.vega if ticker.modelGreeks else None
#                 iv = (
#                     ticker.modelGreeks.impliedVol
#                     if ticker.modelGreeks and ticker.modelGreeks.impliedVol
#                     else sigma
#                 )
#                 source = "IBKR"
# 
#             doc = {
#                 "symbol": symbol,
#                 "conId": opt.conId,
#                 "date": quote_date,          # ✅ FIXED
#                 "expiry": expiry,
#                 "strike": strike,
#                 "right": "C",
#                 "last": float(price),
#                 "iv": float(iv) if iv else None,
#                 "delta": delta,
#                 "gamma": gamma,
#                 "theta": theta,
#                 "vega": vega,
#                 "source": source,
#             }
# 
#             db.option_quotes.update_one(
#                 {
#                     "symbol": symbol,
#                     "date": quote_date,
#                     "expiry": expiry,
#                     "strike": strike,
#                     "right": "C",
#                 },
#                 {"$set": doc},
#                 upsert=True,
#             )


# Notes:
#   * Uses IB’s modelGreeks → same as TWS
#   * You should run this daily
#   * max_contracts prevents pacing violations

#### Main Runner
async def fetch_IBKR_to_MongoDB():
    symbol = "QQQ"

    ib = IB()
    ib.errorEvent += error_handler

    await ib.connectAsync(IB_HOST, IB_PORT, clientId=IB_CLIENT_ID)

    mongo = MongoClient()
    db = mongo.trading

    print("Downloading stock bars...")
    await ingest_stock_bars(ib, db, symbol, duration="2 Y")
    print("Stock bars complete.")
    
    print("Downloading option chains...")
    await ingest_option_chains(ib, db, symbol)
    print("Option chains complete.")

    print("Downloading option quotes...")
    await ingest_option_quotes(ib, db, symbol)
    print("Option quotes complete.")

    ib.disconnect()

async def main():
    # Step A – One-time ingestion (offline / cron / manual)
    await fetch_IBKR_to_MongoDB()

    # Step B - Preload MongoDB → Redis (right before backtest) (fast, local, memory)
    # Step C - Redis → Backtrader (ultra-fast, synchronous)

if __name__ == "__main__":

    util.startLoop()
    asyncio.run(main())
