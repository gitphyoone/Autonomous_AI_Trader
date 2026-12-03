"""In-memory stand-in for the Windows-only MetaTrader5 package (tests only).

Candles come from tests/fixtures (real XM data), shifted so the latest closed
candle is "just closed" in broker server time (UTC+2).
"""
import time as _time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

FIXTURES = Path(__file__).parent / "fixtures"
SERVER_OFFSET = 2 * 3600

TIMEFRAME_M5, TIMEFRAME_M15, TIMEFRAME_H1 = 5, 15, 16385
_TF_SECONDS = {TIMEFRAME_M5: 300, TIMEFRAME_M15: 900, TIMEFRAME_H1: 3600}
_TF_NAME = {TIMEFRAME_M5: "M5", TIMEFRAME_M15: "M15", TIMEFRAME_H1: "H1"}

ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_CONTEST, ACCOUNT_TRADE_MODE_REAL = 0, 1, 2
SYMBOL_TRADE_MODE_FULL = 4
ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
POSITION_TYPE_BUY, POSITION_TYPE_SELL = 0, 1
ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
ORDER_TIME_GTC = 0
TRADE_ACTION_DEAL = 1
DEAL_ENTRY_IN = 0
TRADE_RETCODE_PLACED, TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL = 10008, 10009, 10010

SYMBOLS = {
    "EURUSD": dict(digits=5, point=1e-5, spread=19, base="EUR", quote="USD", to_jpy=155.0),
    "USDJPY": dict(digits=3, point=1e-3, spread=21, base="USD", quote="JPY", to_jpy=1.0),
}


class State:
    def reset(self):
        self.trade_mode = ACCOUNT_TRADE_MODE_DEMO
        self.algo_trading = True
        self.equity = 1_000_000.0
        self.positions = []
        self.deals = []
        self.sent = []
        self.checks = []
        self.tick_lag = 5            # seconds behind server now
        self.spread_override = {}
        self.filling_flags = 2       # IOC only
        self.reject_fillings = set()
        self.volume_min = 0.01
        self.ticket = 1000


S = State()
S.reset()


def _server_now():
    return int(_time.time()) + SERVER_OFFSET


def _close(symbol):
    return float(pd.read_csv(FIXTURES / f"{symbol}_M5.csv")["close"].iloc[-1])


# ---------------- API ----------------
def initialize(**kwargs): return True
def shutdown(): return None
def last_error(): return (1, "Success")


def account_info():
    return NS(login=99990001, server="XMTrading-MT5 3", currency="JPY", balance=S.equity,
              equity=S.equity, margin_free=S.equity * 0.9, leverage=1000,
              trade_mode=S.trade_mode, trade_allowed=True)


def terminal_info(): return NS(trade_allowed=S.algo_trading)


def symbol_info(symbol):
    spec = SYMBOLS.get(symbol)
    if spec is None:
        return None
    return NS(name=symbol, digits=spec["digits"], point=spec["point"], trade_stops_level=0,
              trade_freeze_level=0, volume_min=S.volume_min, volume_max=100.0, volume_step=0.01,
              filling_mode=S.filling_flags, trade_mode=SYMBOL_TRADE_MODE_FULL,
              currency_base=spec["base"], currency_profit=spec["quote"])


def symbols_get(): return [NS(name=n) for n in SYMBOLS]
def symbol_select(symbol, enable): return symbol in SYMBOLS


def symbol_info_tick(symbol):
    spec = SYMBOLS.get(symbol)
    if spec is None:
        return None
    bid = _close(symbol)
    spread = S.spread_override.get(symbol, spec["spread"])
    return NS(time=_server_now() - S.tick_lag, bid=bid, ask=round(bid + spread * spec["point"], spec["digits"]))


def copy_rates_from_pos(symbol, timeframe, start, count):
    df = pd.read_csv(FIXTURES / f"{symbol}_{_TF_NAME[timeframe]}.csv").tail(count).reset_index(drop=True)
    sec = _TF_SECONDS[timeframe]
    last_open = (_server_now() // sec) * sec - sec * start
    times = last_open - sec * np.arange(len(df) - 1, -1, -1)
    out = np.zeros(len(df), dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
                                   ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"),
                                   ("real_volume", "i8")])
    out["time"] = times
    for col in ("open", "high", "low", "close", "tick_volume", "spread", "real_volume"):
        out[col] = df[col].values
    return out


def positions_get(): return tuple(S.positions)
def history_deals_get(date_from, date_to): return tuple(S.deals)


def order_calc_profit(order_type, symbol, volume, price_open, price_close):
    spec = SYMBOLS[symbol]
    direction = 1 if order_type == ORDER_TYPE_BUY else -1
    return (price_close - price_open) * direction * 100_000 * volume * spec["to_jpy"]


def order_calc_margin(order_type, symbol, volume, price):
    return 100_000 * volume * SYMBOLS[symbol]["to_jpy"] * price / 1000


def order_check(request):
    S.checks.append(dict(request))
    if request["type_filling"] in S.reject_fillings:
        return NS(retcode=10030, comment="Unsupported filling mode")
    return NS(retcode=0, comment="Done")


def order_send(request):
    S.sent.append(dict(request))
    S.ticket += 1
    S.positions.append(NS(ticket=S.ticket, symbol=request["symbol"], magic=request["magic"],
                          type=request["type"], volume=request["volume"]))
    S.deals.append(NS(magic=request["magic"], entry=DEAL_ENTRY_IN))
    return NS(retcode=TRADE_RETCODE_DONE, comment="Request executed", order=S.ticket,
              deal=S.ticket, price=request["price"])
