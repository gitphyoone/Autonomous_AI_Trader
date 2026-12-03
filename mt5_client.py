"""Single MT5 connection shared by data, risk and execution.

MT5 returns candle/tick times as "server wall-clock time encoded as epoch".
We convert UTC now -> server now with the broker offset, so freshness checks
work, and a closed market (weekend/holiday) shows up as STALE.
"""
import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import pandas as pd

log = logging.getLogger(__name__)

TIMEFRAMES = {
    "M5": (mt5.TIMEFRAME_M5, 300),
    "M15": (mt5.TIMEFRAME_M15, 900),
    "H1": (mt5.TIMEFRAME_H1, 3600),
}
MAX_TICK_AGE_SECONDS = 300
# symbol_info.filling_mode bit flags (not exported by the python package)
SYMBOL_FILLING_FOK = 1
SYMBOL_FILLING_IOC = 2


class StaleDataError(RuntimeError):
    pass


def ny_close_offset_hours(now_utc=None):
    """GMT+2 in winter, GMT+3 in summer (server midnight = 17:00 New York)."""
    now_utc = now_utc or datetime.now(timezone.utc)
    ny = now_utc.astimezone(ZoneInfo("America/New_York"))
    return ny.utcoffset().total_seconds() / 3600 + 7


class MT5Client:
    def __init__(self, settings):
        self.s = settings
        self.connected = False
        self.account = None
        self._symbols = {}

    # ---------------- connection ----------------
    def connect(self):
        if self.connected and mt5.terminal_info() is not None:
            return self.account
        kwargs = {}
        if self.s.mt5_path:
            kwargs["path"] = self.s.mt5_path
        if self.s.mt5_login:
            kwargs.update(login=int(self.s.mt5_login), password=self.s.mt5_password,
                          server=self.s.mt5_server)
        if not mt5.initialize(**kwargs):
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        self.account = mt5.account_info()
        if self.account is None:
            mt5.shutdown()
            raise RuntimeError(f"MT5 account info unavailable: {mt5.last_error()}")
        self.connected = True
        log.info("MT5 connected | login=%s server=%s currency=%s demo=%s",
                 self.account.login, self.account.server, self.account.currency, self.is_demo())
        return self.account

    def shutdown(self):
        if self.connected:
            mt5.shutdown()
            self.connected = False

    def refresh_account(self):
        self.account = mt5.account_info()
        if self.account is None:
            raise RuntimeError(f"Account info unavailable: {mt5.last_error()}")
        return self.account

    def is_demo(self):
        return self.account is not None and self.account.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO

    def terminal_trade_allowed(self):
        info = mt5.terminal_info()
        return bool(info and info.trade_allowed)

    # ---------------- time ----------------
    def offset_hours(self):
        if self.s.broker_utc_offset_hours is not None:
            return self.s.broker_utc_offset_hours
        return ny_close_offset_hours()

    def server_now(self):
        return datetime.now(timezone.utc).timestamp() + self.offset_hours() * 3600

    def server_date(self):
        return datetime.fromtimestamp(self.server_now(), tz=timezone.utc).date().isoformat()

    def observed_offset_hours(self, symbol):
        """Diagnostic: offset implied by the latest tick (only valid while market is open)."""
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return None
        return (tick.time - datetime.now(timezone.utc).timestamp()) / 3600

    # ---------------- symbols ----------------
    def resolve_symbol(self, pair):
        if pair in self._symbols:
            return self._symbols[pair]
        resolved = None
        info = mt5.symbol_info(pair)
        if info is not None:
            resolved = pair
        else:
            candidates = sorted(
                (s.name for s in (mt5.symbols_get() or []) if s.name.upper().startswith(pair.upper())),
                key=lambda n: (len(n), n))
            resolved = candidates[0] if candidates else None
            if len(candidates) > 1:
                log.info("%s: multiple matches %s -> %s", pair, candidates, resolved)
        if resolved and not mt5.symbol_select(resolved, True):
            log.warning("%s: symbol_select(%s) failed: %s", pair, resolved, mt5.last_error())
            resolved = None
        self._symbols[pair] = resolved
        return resolved

    def symbol_info(self, symbol):
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"{symbol}: symbol_info unavailable")
        return info

    # ---------------- market data ----------------
    def tick(self, symbol, check_fresh=True):
        tick = mt5.symbol_info_tick(symbol)
        if tick is None or tick.bid <= 0 or tick.ask <= 0 or tick.ask < tick.bid:
            raise RuntimeError(f"{symbol}: invalid tick")
        if check_fresh:
            age = self.server_now() - tick.time
            if age > MAX_TICK_AGE_SECONDS:
                raise StaleDataError(f"{symbol}: tick age {age:.0f}s (market closed?)")
            if age < -120:
                raise StaleDataError(f"{symbol}: tick {abs(age):.0f}s in the future "
                                     "(check BROKER_UTC_OFFSET_HOURS)")
        return tick

    def candles(self, symbol, timeframe_name, count):
        tf, seconds = TIMEFRAMES[timeframe_name]
        rates = mt5.copy_rates_from_pos(symbol, tf, 1, count)  # pos=1 -> closed candles only
        if rates is None or len(rates) < count:
            got = 0 if rates is None else len(rates)
            raise RuntimeError(f"{symbol} {timeframe_name}: got {got}/{count} candles {mt5.last_error()}")
        df = pd.DataFrame(rates)
        df = df.sort_values("time").reset_index(drop=True)
        if df["time"].duplicated().any():
            raise RuntimeError(f"{symbol} {timeframe_name}: duplicate candles")
        if df[["open", "high", "low", "close"]].isnull().any().any() or (df["high"] < df["low"]).any():
            raise RuntimeError(f"{symbol} {timeframe_name}: invalid OHLC")
        age = self.server_now() - (int(df["time"].iloc[-1]) + seconds)
        if age > 2 * seconds:
            raise StaleDataError(f"{symbol} {timeframe_name}: last closed candle {age:.0f}s old")
        return df

    # ---------------- positions ----------------
    def positions(self, magic_only=True):
        positions = mt5.positions_get()
        if positions is None:
            raise RuntimeError(f"positions_get failed: {mt5.last_error()}")
        if magic_only:
            positions = [p for p in positions if p.magic == self.s.magic]
        return list(positions)

    def today_deals_count(self):
        """Entries opened today (server day) by this agent - survives restarts."""
        now = self.server_now()
        day_start = int(now // 86400 * 86400)
        deals = mt5.history_deals_get(day_start, int(now) + 3600)
        if deals is None:
            return 0
        return sum(1 for d in deals if d.magic == self.s.magic and d.entry == mt5.DEAL_ENTRY_IN)
