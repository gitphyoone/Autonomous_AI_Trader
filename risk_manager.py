"""Deterministic risk engine. The AI cannot override anything in here."""
import json
import logging
import math
from dataclasses import dataclass, asdict

import MetaTrader5 as mt5

log = logging.getLogger(__name__)


@dataclass
class TradePlan:
    pair: str
    symbol: str
    side: str
    entry: float
    sl: float
    tp: float
    sl_distance: float
    spread_points: float
    volume: float
    risk_cash: float
    risk_pct: float
    rr: float

    def to_dict(self):
        return asdict(self)


class RiskRejected(Exception):
    pass


# ---------------- pure helpers (unit-tested) ----------------
def floor_volume(raw, step, vmin, vmax, max_lot):
    if not all(math.isfinite(x) and x > 0 for x in (raw, step, vmin, vmax)):
        raise RiskRejected("Invalid volume spec")
    capped = min(raw, vmax, max_lot)
    volume = math.floor(capped / step + 1e-9) * step
    volume = round(volume, 8)
    if volume < vmin:
        # Never round UP to the broker minimum: that would exceed the risk budget.
        raise RiskRejected(f"Risk-based volume {raw:.4f} below broker minimum {vmin}")
    return volume


def currency_exposure(legs):
    """legs: iterable of (base, quote, side). BUY = long base / short quote."""
    exposure = {}
    for base, quote, side in legs:
        sign = 1 if side == "BUY" else -1
        exposure[base] = exposure.get(base, 0) + sign
        exposure[quote] = exposure.get(quote, 0) - sign
    return exposure


def build_levels(side, bid, ask, atr_value, sl_atr_mult, rr, point, digits, stops_level_points):
    entry = ask if side == "BUY" else bid
    min_distance = (stops_level_points + 10) * point + (ask - bid)
    sl_distance = max(atr_value * sl_atr_mult, min_distance)
    if side == "BUY":
        sl, tp = entry - sl_distance, entry + sl_distance * rr
    else:
        sl, tp = entry + sl_distance, entry - sl_distance * rr
    return round(entry, digits), round(sl, digits), round(tp, digits), sl_distance


# ---------------- engine ----------------
class RiskManager:
    def __init__(self, settings, client):
        self.s = settings
        self.c = client
        self.state = None

    # ---- daily baseline (auto-resets at broker server midnight) ----
    def _state_file(self):
        return self.s.state_dir / f"daily_risk_{self.c.account.login}.json"

    def update_daily_state(self):
        account = self.c.refresh_account()
        today = self.c.server_date()
        path = self._state_file()
        state = None
        if path.exists():
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("Corrupt daily state file, recreating")
        if not state or state.get("server_date") != today or state.get("login") != account.login:
            state = {"login": account.login, "server": account.server, "currency": account.currency,
                     "server_date": today, "start_equity": float(account.equity)}
            path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            log.info("New daily baseline %s: equity %.2f %s", today, account.equity, account.currency)
        start = float(state["start_equity"])
        loss_pct = max(0.0, (start - float(account.equity)) / start * 100) if start > 0 else 100.0
        state["daily_loss_pct"] = round(loss_pct, 3)
        state["equity"] = float(account.equity)
        self.state = state
        return state

    # ---- account-level gate: run BEFORE spending AI calls ----
    def account_gate(self):
        if self.s.kill_switch_file.exists():
            return False, "KILL_SWITCH: STOP file present"
        state = self.update_daily_state()
        if state["daily_loss_pct"] >= self.s.max_daily_loss_pct:
            return False, f"DAILY_LOSS_LIMIT: {state['daily_loss_pct']:.2f}% >= {self.s.max_daily_loss_pct}%"
        open_count = len(self.c.positions())
        if open_count >= self.s.max_open_positions:
            return False, f"MAX_POSITIONS: {open_count}/{self.s.max_open_positions}"
        trades_today = self.c.today_deals_count()
        if trades_today >= self.s.max_trades_per_day:
            return False, f"MAX_TRADES_PER_DAY: {trades_today}/{self.s.max_trades_per_day}"
        return True, f"OK (daily loss {state['daily_loss_pct']:.2f}%, open {open_count}, today {trades_today})"

    def symbol_has_position(self, symbol):
        return any(p.symbol == symbol for p in self.c.positions())

    def _legs(self, extra=None):
        legs = []
        for p in self.c.positions():
            info = self.c.symbol_info(p.symbol)
            side = "BUY" if p.type == mt5.POSITION_TYPE_BUY else "SELL"
            legs.append((info.currency_base, info.currency_profit, side))
        if extra:
            legs.append(extra)
        return legs

    # ---- per-signal plan ----
    def spread_check(self, symbol, atr_value):
        """Cheap deterministic pre-filter so we don't pay for AI on untradeable spreads."""
        info = self.c.symbol_info(symbol)
        tick = self.c.tick(symbol)
        spread_points = (tick.ask - tick.bid) / info.point
        if spread_points > self.s.max_spread_points:
            raise RiskRejected(f"SPREAD_HARD_CAP: {spread_points:.1f} > {self.s.max_spread_points} pts")
        sl_distance = atr_value * self.s.sl_atr_mult
        ratio = (tick.ask - tick.bid) / sl_distance * 100
        if ratio > self.s.max_spread_to_sl_pct:
            raise RiskRejected(f"SPREAD_TO_SL: {ratio:.1f}% > {self.s.max_spread_to_sl_pct}%")
        return round(spread_points, 1), round(ratio, 1)

    def build_plan(self, pair, symbol, side, atr_value, trend_h1):
        if side not in ("BUY", "SELL"):
            raise RiskRejected("No trade side")
        if self.s.require_h1_alignment and (
                (side == "BUY" and trend_h1 == "BEARISH") or (side == "SELL" and trend_h1 == "BULLISH")):
            raise RiskRejected(f"H1_TREND_CONFLICT: {side} vs H1 {trend_h1}")
        if self.symbol_has_position(symbol):
            raise RiskRejected("ALREADY_IN_POSITION")

        info = self.c.symbol_info(symbol)
        if info.trade_mode != mt5.SYMBOL_TRADE_MODE_FULL:
            raise RiskRejected(f"Symbol trade_mode={info.trade_mode} (not full trading)")

        exposure = currency_exposure(self._legs((info.currency_base, info.currency_profit, side)))
        over = {k: v for k, v in exposure.items() if abs(v) > self.s.max_currency_exposure}
        if over:
            raise RiskRejected(f"CURRENCY_EXPOSURE: {over}")

        tick = self.c.tick(symbol)
        spread_points, _ = self.spread_check(symbol, atr_value)
        entry, sl, tp, sl_distance = build_levels(
            side, tick.bid, tick.ask, atr_value, self.s.sl_atr_mult, self.s.reward_risk,
            info.point, info.digits, info.trade_stops_level)

        order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
        one_lot_loss = mt5.order_calc_profit(order_type, symbol, 1.0, entry, sl)
        if one_lot_loss is None or not math.isfinite(one_lot_loss) or one_lot_loss >= 0:
            raise RiskRejected(f"Cannot compute 1-lot loss: {mt5.last_error()}")
        equity = float(self.c.refresh_account().equity)
        risk_cash = equity * self.s.risk_per_trade_pct / 100
        volume = floor_volume(risk_cash / abs(one_lot_loss), info.volume_step, info.volume_min,
                              info.volume_max, self.s.max_lot)
        actual_risk = abs(one_lot_loss) * volume
        return TradePlan(pair=pair, symbol=symbol, side=side, entry=entry, sl=sl, tp=tp,
                         sl_distance=round(sl_distance, info.digits), spread_points=spread_points,
                         volume=volume, risk_cash=round(actual_risk, 2),
                         risk_pct=round(actual_risk / equity * 100, 3), rr=self.s.reward_risk)
