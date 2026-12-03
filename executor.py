"""Demo-only order execution with hard guards and a journal."""
import json
import logging
from datetime import datetime, timezone

import MetaTrader5 as mt5

from mt5_client import SYMBOL_FILLING_FOK, SYMBOL_FILLING_IOC

log = logging.getLogger(__name__)

ACCEPTED = {mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED, mt5.TRADE_RETCODE_DONE_PARTIAL}
RETCODE_INVALID_FILL = 10030


class ExecutionBlocked(RuntimeError):
    pass


def filling_candidates(filling_flags):
    """Map symbol filling flags -> ORDER_FILLING_* in preference order."""
    out = []
    if filling_flags & SYMBOL_FILLING_FOK:
        out.append(mt5.ORDER_FILLING_FOK)
    if filling_flags & SYMBOL_FILLING_IOC:
        out.append(mt5.ORDER_FILLING_IOC)
    out.append(mt5.ORDER_FILLING_RETURN)
    return out


class DemoExecutor:
    def __init__(self, settings, client):
        self.s = settings
        self.c = client
        self.journal = settings.report_dir / "execution_journal.jsonl"

    def guard(self):
        """Raise unless every safety condition for sending a demo order holds."""
        if not self.s.demo_execution_enabled:
            raise ExecutionBlocked("DEMO_EXECUTION_ENABLED is not true")
        account = self.c.refresh_account()
        if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise ExecutionBlocked(f"Account {account.login} is NOT a demo account")
        if self.s.expected_demo_login and str(account.login) != self.s.expected_demo_login:
            raise ExecutionBlocked(f"Login {account.login} != EXPECTED_DEMO_LOGIN")
        if self.s.expected_demo_server and account.server != self.s.expected_demo_server:
            raise ExecutionBlocked(f"Server {account.server} != EXPECTED_DEMO_SERVER")
        if not self.c.terminal_trade_allowed():
            raise ExecutionBlocked("MT5 'Algo Trading' button is OFF")
        if not account.trade_allowed:
            raise ExecutionBlocked("Trading not allowed for this account")
        return account

    def _write(self, record):
        with open(self.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def execute(self, plan, ai):
        account = self.guard()
        symbol, side = plan.symbol, plan.side
        info = self.c.symbol_info(symbol)
        tick = self.c.tick(symbol)
        price = float(tick.ask if side == "BUY" else tick.bid)
        if side == "BUY" and not plan.sl < price < plan.tp:
            raise ExecutionBlocked(f"Price moved: BUY needs SL<{price}<TP")
        if side == "SELL" and not plan.tp < price < plan.sl:
            raise ExecutionBlocked(f"Price moved: SELL needs TP<{price}<SL")
        min_dist = (info.trade_stops_level + info.trade_freeze_level) * info.point
        if abs(price - plan.sl) <= min_dist or abs(price - plan.tp) <= min_dist:
            raise ExecutionBlocked("Stops inside broker stop/freeze level")

        order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
        margin = mt5.order_calc_margin(order_type, symbol, plan.volume, price)
        if margin is None or margin > account.margin_free:
            raise ExecutionBlocked(f"Insufficient/unknown margin: need {margin}, free {account.margin_free}")

        request = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": plan.volume,
            "type": order_type, "price": price, "sl": plan.sl, "tp": plan.tp,
            "deviation": self.s.max_deviation_points, "magic": self.s.magic,
            "comment": f"AI {ai['confidence']:.0f}", "type_time": mt5.ORDER_TIME_GTC,
        }
        check = None
        for filling in filling_candidates(info.filling_mode):
            request["type_filling"] = filling
            check = mt5.order_check(request)
            if check is not None and check.retcode in (0, mt5.TRADE_RETCODE_DONE):
                break
            if check is None or check.retcode != RETCODE_INVALID_FILL:
                break
        if check is None or check.retcode not in (0, mt5.TRADE_RETCODE_DONE):
            raise ExecutionBlocked(f"order_check rejected: {getattr(check, 'retcode', None)} "
                                   f"{getattr(check, 'comment', mt5.last_error())}")

        # Last-moment duplicate guard
        if any(p.symbol == symbol for p in self.c.positions()):
            raise ExecutionBlocked("Position appeared on symbol before send")

        result = mt5.order_send(request)
        record = {
            "time_utc": datetime.now(timezone.utc).isoformat(), "login": account.login,
            "plan": plan.to_dict(), "request_price": price, "type_filling": request["type_filling"],
            "ai_confidence": ai["confidence"], "ai_reason": ai["reason"],
            "retcode": getattr(result, "retcode", None), "comment": getattr(result, "comment", None),
            "order": getattr(result, "order", None), "deal": getattr(result, "deal", None),
            "fill_price": getattr(result, "price", None), "last_error": str(mt5.last_error()),
        }
        self._write(record)
        if result is None or result.retcode not in ACCEPTED:
            raise ExecutionBlocked(f"order_send failed: {record['retcode']} {record['comment']}")
        log.info("ORDER FILLED %s %s %.2f @ %s SL %s TP %s ticket %s",
                 side, symbol, plan.volume, record["fill_price"], plan.sl, plan.tp, record["order"])
        return record
